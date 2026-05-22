import argparse
import os
import random
import sys
from pathlib import Path
from typing import Union

import matplotlib

if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

try:
    import torch_npu  # noqa: F401
except ImportError:
    pass


try:
    BASE_DIR = Path(__file__).resolve().parent
except NameError:
    BASE_DIR = Path.cwd()


DATA_PATH = "data/real_points.npy"
MODEL_DIR = "model"
OUTPUT_DIR = "results"
RECOVER_MODEL_NAME = "recover_model.pt"
RECOVER_COEF_NAME = "recover_coef.pt"
SHOW_FIGURES = None  # None: show automatically in notebook, hide during python train.py.


class PINN(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, num_layers: int):
        super().__init__()
        layers = [nn.Linear(input_dim, hidden_dim), nn.Tanh()]
        for _ in range(num_layers - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.Tanh()])
        layers.append(nn.Linear(hidden_dim, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class CoefNet(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, num_layers: int):
        super().__init__()
        layers = [nn.Linear(input_dim, hidden_dim), nn.Tanh()]
        for _ in range(num_layers - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.Tanh()])
        layers.append(nn.Linear(hidden_dim, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def resolve_path(path: str, base_dir: Union[str, Path] = BASE_DIR) -> str:
    expanded = Path(path).expanduser()
    if expanded.is_absolute():
        return str(expanded)
    return str(Path(base_dir) / expanded)


def ensure_writable_dir(path: str, fallback_name: str, base_dir: Union[str, Path] = BASE_DIR) -> str:
    requested = resolve_path(path, base_dir)
    try:
        os.makedirs(requested, exist_ok=True)
        test_path = os.path.join(requested, ".write_test")
        with open(test_path, "w", encoding="utf-8") as f:
            f.write("ok")
        os.remove(test_path)
        return requested
    except (PermissionError, OSError) as exc:
        fallback = resolve_path(fallback_name, base_dir)
        os.makedirs(fallback, exist_ok=True)
        print(f"[warn] cannot write to {requested}: {exc}")
        print(f"[warn] using fallback directory {fallback}")
        return fallback


def npu_is_available() -> bool:
    return hasattr(torch, "npu") and torch.npu.is_available()


def resolve_device(device_arg: str = "auto") -> torch.device:
    device_arg = (device_arg or "auto").lower()

    if device_arg in ("auto", "gpu-npu-cpu"):
        if torch.cuda.is_available():
            return torch.device("cuda")
        if npu_is_available():
            return torch.device("npu")
        return torch.device("cpu")

    if device_arg in ("gpu", "cuda"):
        if torch.cuda.is_available():
            return torch.device("cuda")
        if npu_is_available():
            return torch.device("npu")
        return torch.device("cpu")

    if device_arg.startswith("cuda"):
        if torch.cuda.is_available():
            return torch.device(device_arg)
        if npu_is_available():
            return torch.device("npu")
        return torch.device("cpu")

    if device_arg.startswith("npu"):
        if npu_is_available():
            return torch.device(device_arg)
        return torch.device("cpu")

    return torch.device("cpu")


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if npu_is_available():
        torch.npu.manual_seed_all(seed)


def generate_points(num_points: int, device: torch.device) -> torch.Tensor:
    x = torch.linspace(-1.0, 1.0, num_points, device=device)
    y = torch.linspace(-1.0, 1.0, num_points, device=device)
    try:
        xx, yy = torch.meshgrid(x, y, indexing="ij")
    except TypeError:
        xx, yy = torch.meshgrid(x, y)
    return torch.stack([xx.flatten(), yy.flatten()], dim=1)


def load_points(data_path: str, num_points: int, device: torch.device) -> torch.Tensor:
    if data_path and os.path.exists(data_path):
        arr = np.load(data_path)
        if arr.ndim != 2 or arr.shape[1] != 2:
            raise ValueError("real_points.npy must be an N x 2 numpy array.")
        return torch.tensor(arr, dtype=torch.float32, device=device)

    print(f"[warn] data file not found at {data_path}. Falling back to simulated grid.")
    return generate_points(num_points, device)


def boundary_condition(points: torch.Tensor) -> torch.Tensor:
    return torch.cos(points[:, 0]).unsqueeze(1)


def exact_solution(points: torch.Tensor) -> torch.Tensor:
    return torch.cos(points[:, 0]).unsqueeze(1)


def select_boundary_points(points: torch.Tensor) -> torch.Tensor:
    mask = (
        (points[:, 0] == -1)
        | (points[:, 0] == 1)
        | (points[:, 1] == -1)
        | (points[:, 1] == 1)
    )
    return points[mask]


def grad(outputs: torch.Tensor, inputs: torch.Tensor) -> torch.Tensor:
    return torch.autograd.grad(
        outputs,
        inputs,
        grad_outputs=torch.ones_like(outputs),
        create_graph=True,
        retain_graph=True,
    )[0]


def recover_loss(
    model,
    coef_net,
    points: torch.Tensor,
    lambda_pde=1.1,
    lambda_bc=1.0,
    lambda_data=1.0,
    lambda_tau=0.0,
    target_tau_mean=0.3,
):
    points = points.clone().detach().requires_grad_(True)
    u = model(points)
    tau = coef_net(points)

    grad_u = grad(u, points)
    grad_ux = grad_u[:, 0:1]
    grad_uy = grad_u[:, 1:2]

    grad_uxx = grad(grad_ux * tau, points)[:, 0:1]
    grad_uyy = grad(grad_uy * tau, points)[:, 1:2]

    res = grad_uxx + grad_uyy + u
    loss_pde = torch.mean(res ** 2)

    boundary_points = select_boundary_points(points)
    if boundary_points.numel() == 0:
        loss_bc = torch.zeros((), dtype=points.dtype, device=points.device)
    else:
        pred_bc = model(boundary_points)
        true_bc = boundary_condition(boundary_points)
        loss_bc = torch.mean((pred_bc - true_bc) ** 2)

    u_data = exact_solution(points)
    loss_data = torch.mean((u - u_data) ** 2)
    loss_tau = torch.mean((tau - target_tau_mean) ** 2)

    total = lambda_pde * loss_pde + lambda_bc * loss_bc + lambda_data * loss_data + lambda_tau * loss_tau
    return total, loss_pde, loss_bc, loss_data, loss_tau


def save_loss_curve(history, save_path: str):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    epochs = np.arange(1, len(history["total"]) + 1)

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["total"], label="total")
    plt.plot(epochs, history["pde"], label="pde", alpha=0.85)
    plt.plot(epochs, history["bc"], label="bc", alpha=0.85)
    plt.plot(epochs, history["data"], label="data", alpha=0.85)
    plt.yscale("log")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def in_notebook() -> bool:
    return "ipykernel" in sys.modules


def display_image(image_path: str, show_figures=None):
    if show_figures is None:
        show_figures = in_notebook()
    if not show_figures:
        return

    try:
        from IPython.display import Image, display
    except ImportError:
        print("[warn] IPython is not available, skip inline image display.")
        return

    if os.path.exists(image_path):
        print(f"Display figure: {image_path}")
        display(Image(filename=image_path))


def train_recover(
    data_path: str = DATA_PATH,
    model_dir: str = MODEL_DIR,
    output_dir: str = OUTPUT_DIR,
    device: str = "auto",
    seed: int = 42,
    num_points: int = 100,
    hidden_dim: int = 50,
    num_layers: int = 3,
    train_epochs: int = 5000,
    lr: float = 1e-3,
    save_every: int = 100,
    lambda_pde: float = 1.1,
    lambda_bc: float = 1.0,
    lambda_data: float = 1.0,
    lambda_tau: float = 10.0,
    target_tau_mean: float = 0.3,
    base_dir: Union[str, Path] = BASE_DIR,
    show_figures=SHOW_FIGURES,
):
    base_dir = Path(base_dir).expanduser().resolve()
    data_path = resolve_path(data_path, base_dir)
    model_dir = ensure_writable_dir(model_dir, "model", base_dir)
    output_dir = ensure_writable_dir(output_dir, "results", base_dir)

    device_obj = resolve_device(device)
    set_seed(seed)

    points = load_points(data_path, num_points, device_obj)
    model = PINN(2, hidden_dim, 1, num_layers).to(device_obj)
    coef_net = CoefNet(2, hidden_dim, 1, num_layers).to(device_obj)
    optimizer = torch.optim.Adam(list(model.parameters()) + list(coef_net.parameters()), lr=lr)

    history = {"total": [], "pde": [], "bc": [], "data": []}
    print(f"Working directory: {Path.cwd()}")
    print(f"Using device: {device_obj}")
    print(f"Loaded points from: {data_path}")
    print(f"Training recover model for {train_epochs} epochs")

    for epoch in range(1, train_epochs + 1):
        optimizer.zero_grad()
        total, loss_pde, loss_bc, loss_data, loss_tau = recover_loss(
            model,
            coef_net,
            points,
            lambda_pde=lambda_pde,
            lambda_bc=lambda_bc,
            lambda_data=lambda_data,
            lambda_tau=lambda_tau,
            target_tau_mean=target_tau_mean,
        )
        total.backward()
        optimizer.step()

        history["total"].append(float(total.detach().cpu().item()))
        history["pde"].append(float(loss_pde.detach().cpu().item()))
        history["bc"].append(float(loss_bc.detach().cpu().item()))
        history["data"].append(float(loss_data.detach().cpu().item()))

        if epoch == 1 or epoch % save_every == 0 or epoch == train_epochs:
            print(
                f"[train][recover] epoch={epoch}/{train_epochs} "
                f"loss={history['total'][-1]:.6e} "
                f"pde={history['pde'][-1]:.6e} "
                f"bc={history['bc'][-1]:.6e} "
                f"data={history['data'][-1]:.6e} "
                f"tau_reg={float(loss_tau.detach().cpu().item()):.6e}"
            )

    recover_model_path = os.path.join(model_dir, RECOVER_MODEL_NAME)
    recover_coef_path = os.path.join(model_dir, RECOVER_COEF_NAME)
    torch.save(model.state_dict(), recover_model_path)
    torch.save(coef_net.state_dict(), recover_coef_path)

    loss_curve_path = os.path.join(output_dir, "train_recover_loss.png")
    metrics_path = os.path.join(output_dir, "train_recover_metrics.txt")
    save_loss_curve(history, loss_curve_path)

    with open(metrics_path, "w", encoding="utf-8") as f:
        f.write(f"final_loss={history['total'][-1]:.8f}\n")
        f.write(f"final_pde_loss={history['pde'][-1]:.8f}\n")
        f.write(f"final_bc_loss={history['bc'][-1]:.8f}\n")
        f.write(f"final_data_loss={history['data'][-1]:.8f}\n")
        f.write(f"epochs={train_epochs}\n")
        f.write(f"lr={lr:.8f}\n")
        f.write(f"hidden_dim={hidden_dim}\n")
        f.write(f"num_layers={num_layers}\n")
        f.write(f"device={device_obj}\n")
        f.write(f"lambda_tau={lambda_tau:.8f}\n")
        f.write(f"target_tau_mean={target_tau_mean:.8f}\n")

    print(f"Saved recover model to: {recover_model_path}")
    print(f"Saved recover coef to: {recover_coef_path}")
    print(f"Saved loss curve to: {loss_curve_path}")
    print(f"Saved train metrics to: {metrics_path}")
    display_image(loss_curve_path, show_figures=show_figures)

    return {
        "recover_model_path": recover_model_path,
        "recover_coef_path": recover_coef_path,
        "loss_curve_path": loss_curve_path,
        "metrics_path": metrics_path,
        "history": history,
    }


def parse_args(argv=None):
    if argv is None and "ipykernel" in sys.modules:
        argv = []

    parser = argparse.ArgumentParser(description="Train standalone PINNrever recover model.")
    parser.add_argument("--data_path", type=str, default=DATA_PATH)
    parser.add_argument("--model_dir", type=str, default=MODEL_DIR)
    parser.add_argument("--output_dir", type=str, default=OUTPUT_DIR)
    parser.add_argument("--device", type=str, default="auto", help="Device priority: gpu -> npu -> cpu when set to auto.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_points", type=int, default=100)
    parser.add_argument("--hidden_dim", type=int, default=50)
    parser.add_argument("--num_layers", type=int, default=3)
    parser.add_argument("--train_epochs", type=int, default=5000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--save_every", type=int, default=100)
    parser.add_argument("--lambda_pde", type=float, default=1.1)
    parser.add_argument("--lambda_bc", type=float, default=1.0)
    parser.add_argument("--lambda_data", type=float, default=1.0)
    parser.add_argument("--lambda_tau", type=float, default=10.0)
    parser.add_argument("--target_tau_mean", type=float, default=0.3)
    parser.add_argument("--base_dir", type=str, default=str(BASE_DIR))
    parser.add_argument(
        "--show_figures",
        action="store_true",
        default=None,
        help="Display the saved loss curve inline when IPython is available.",
    )
    args, _ = parser.parse_known_args(argv)
    return args


def main(argv=None):
    args = parse_args(argv)
    return train_recover(
        data_path=args.data_path,
        model_dir=args.model_dir,
        output_dir=args.output_dir,
        device=args.device,
        seed=args.seed,
        num_points=args.num_points,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        train_epochs=args.train_epochs,
        lr=args.lr,
        save_every=args.save_every,
        lambda_pde=args.lambda_pde,
        lambda_bc=args.lambda_bc,
        lambda_data=args.lambda_data,
        lambda_tau=args.lambda_tau,
        target_tau_mean=args.target_tau_mean,
        base_dir=args.base_dir,
        show_figures=args.show_figures,
    )


if __name__ == "__main__":
    main()
