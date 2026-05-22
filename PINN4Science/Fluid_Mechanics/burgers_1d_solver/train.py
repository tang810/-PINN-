import argparse
import json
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
import torch.autograd as autograd
import torch.nn as nn

try:
    import torch_npu
except ImportError:
    pass

try:
    SCRIPT_DIR = Path(__file__).resolve().parent
except NameError:
    SCRIPT_DIR = Path.cwd()


def find_base_dir(start_dir: Union[str, Path]):
    start_dir = Path(start_dir).expanduser().resolve()
    candidates = [start_dir, start_dir.parent, Path.cwd().resolve(), Path.cwd().resolve().parent]
    for candidate in candidates:
        if (candidate / "data").exists() or (candidate / "model").exists():
            return candidate
    return start_dir


# Default paths relative to the detected project directory.
# BASE_DIR = find_base_dir(SCRIPT_DIR)
# DATA_PATH = "data/real_nu.npy"
# MODEL_DIR = "model"
# OUTPUT_DIR = "results"
# LATEST_PINN_NAME = "latest_pinn.pt"
# GPT_NEURONS_NAME = "gpt_neurons.pt"
# SHOW_FIGURES = None

BASE_DIR = find_base_dir(SCRIPT_DIR)
DATA_PATH = "~/public/Resource/04915fc487ab4af7b137200348f661d3/real_nu.npy"
MODEL_DIR = "model"
OUTPUT_DIR = "results"
LATEST_PINN_NAME = "latest_pinn.pt"
GPT_NEURONS_NAME = "gpt_neurons.pt"
SHOW_FIGURES = None

class BurgersPINN(nn.Module):
    def __init__(self, layers, nu, seed=1234):
        super().__init__()
        torch.manual_seed(seed)
        self.layers = list(layers)
        self.nu = float(nu)
        self.loss_function = nn.MSELoss(reduction="mean")
        self.linears = nn.ModuleList(
            [nn.Linear(self.layers[i], self.layers[i + 1]) for i in range(len(self.layers) - 1)]
        )
        for layer in self.linears:
            nn.init.xavier_normal_(layer.weight.data)
            nn.init.zeros_(layer.bias.data)
        self.activation = nn.Tanh()

    def forward(self, xt):
        a = xt
        for layer in self.linears[:-1]:
            a = self.activation(layer(a))
        return self.linears[-1](a)

    def loss_residual(self, xt_resid, f_hat):
        u = self.forward(xt_resid)
        # PDE residual: u_t + u * u_x - nu * u_xx.
        u_xt = autograd.grad(
            u, xt_resid, torch.ones_like(u), create_graph=True, retain_graph=True
        )[0]
        u_x = u_xt[:, 0:1]
        u_t = u_xt[:, 1:2]
        u_x_grad = autograd.grad(
            u_x, xt_resid, torch.ones_like(u_x), create_graph=True, retain_graph=True
        )[0]
        u_xx = u_x_grad[:, 0:1]
        residual = u_t + u * u_x - self.nu * u_xx
        return self.loss_function(residual, f_hat)

    def loss_data(self, xt, u_true):
        return self.loss_function(self.forward(xt), u_true)

    def loss(self, xt_resid, ic_xt, ic_u, bc_xt, bc_u, f_hat):
        return (
            self.loss_residual(xt_resid, f_hat)
            + self.loss_data(ic_xt, ic_u)
            + self.loss_data(bc_xt, bc_u)
        )


def in_notebook():
    return "ipykernel" in sys.modules


def resolve_path(path: str, base_dir: Union[str, Path] = BASE_DIR):
    expanded = Path(path).expanduser()
    if expanded.is_absolute():
        return str(expanded)
    return str(Path(base_dir) / expanded)


def ensure_writable_dir(path: str, fallback_name: str, base_dir: Union[str, Path] = BASE_DIR):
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


def npu_is_available():
    return hasattr(torch, "npu") and torch.npu.is_available()


def resolve_device(device_arg: str = "auto"):
    # Device priority: GPU -> NPU -> CPU.
    device_arg = (device_arg or "auto").lower()
    if device_arg in ("auto", "gpu-npu-cpu"):
        if torch.cuda.is_available():
            return torch.device("cuda")
        if npu_is_available():
            return torch.device("npu")
        return torch.device("cpu")
    if device_arg.startswith("cuda") and torch.cuda.is_available():
        return torch.device(device_arg)
    if device_arg.startswith("npu") and npu_is_available():
        return torch.device(device_arg)
    return torch.device("cpu")


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if npu_is_available():
        torch.npu.manual_seed_all(seed)


def initial_u(x):
    return -torch.sin(torch.pi * x)


def make_training_data(nc, n_test, bc_pts, ic_pts, device):
    xi, xf, ti, tf = -1.0, 1.0, 0.0, 1.0
    x_resid = torch.linspace(xi, xf, nc, device=device)
    t_resid = torch.linspace(ti, tf, nc, device=device)
    xx_resid, tt_resid = torch.meshgrid(x_resid, t_resid, indexing="ij")
    xt_resid = torch.stack([xx_resid.reshape(-1), tt_resid.reshape(-1)], dim=1)
    xt_resid = xt_resid.requires_grad_(True)
    f_hat = torch.zeros((xt_resid.shape[0], 1), device=device)
    x_ic = torch.linspace(xi, xf, ic_pts, device=device).unsqueeze(1)
    t_ic = torch.zeros_like(x_ic)
    ic_xt = torch.cat([x_ic, t_ic], dim=1)
    ic_u = initial_u(x_ic)
    t_bc = torch.linspace(ti, tf, bc_pts, device=device).unsqueeze(1)
    x_left = torch.full_like(t_bc, xi)
    x_right = torch.full_like(t_bc, xf)
    bc_xt = torch.cat([torch.cat([x_left, t_bc], dim=1), torch.cat([x_right, t_bc], dim=1)], dim=0)
    bc_u = torch.zeros((bc_xt.shape[0], 1), device=device)
    x_test = torch.linspace(xi, xf, n_test, device=device)
    t_test = torch.linspace(ti, tf, n_test, device=device)
    xx_test, tt_test = torch.meshgrid(x_test, t_test, indexing="ij")
    xt_test = torch.stack([xx_test.reshape(-1), tt_test.reshape(-1)], dim=1)
    return xt_resid, f_hat, ic_xt, ic_u, bc_xt, bc_u, xt_test


def load_nu_candidates(data_path: str, data_mode: str):
    if data_mode == "real" and os.path.exists(data_path):
        arr = np.load(data_path).astype(np.float64).reshape(-1)
        arr = arr[(arr > 0.0) & (arr <= 1.0)]
        if arr.size > 0:
            return np.unique(arr)
    return np.linspace(0.005, 1.0, 129)


def choose_neurons(nu_candidates, number_of_neurons):
    count = min(number_of_neurons, len(nu_candidates))
    quantiles = np.linspace(0.0, 1.0, count)
    return np.quantile(nu_candidates, quantiles)


def save_loss_curve(loss_history, output_path):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.figure(figsize=(8, 5))
    plt.plot(np.arange(1, len(loss_history) + 1), loss_history, label="PINN loss")
    plt.yscale("log")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Burgers PINN training loss")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def display_images(image_paths, show_figures=None):
    if show_figures is None:
        show_figures = in_notebook()
    if not show_figures:
        return
    try:
        from IPython.display import Image, display
    except ImportError:
        print("[warn] IPython is not available, skip inline image display.")
        return
    for image_path in image_paths:
        if os.path.exists(image_path):
            print(f"Display figure: {image_path}")
            display(Image(filename=image_path))


def train_burgers(
    data_path: str = DATA_PATH,
    data: str = "real",
    model_dir: str = MODEL_DIR,
    output_dir: str = OUTPUT_DIR,
    device: str = "auto",
    seed: int = 1234,
    nu: float = None,
    nc: int = 100,
    n_test: int = 100,
    bc_pts: int = 200,
    ic_pts: int = 200,
    hidden_dim: int = 20,
    hidden_layers: int = 4,
    epochs: int = 60000,
    lr: float = 0.005,
    tol: float = 2e-5,
    number_of_neurons: int = 9,
    save_every: int = 1000,
    base_dir: Union[str, Path] = BASE_DIR,
    show_figures=SHOW_FIGURES,
):
    # Resolve all paths from the standalone file directory.
    base_dir = Path(base_dir).expanduser().resolve()
    data_path = resolve_path(data_path, base_dir)
    model_dir = ensure_writable_dir(model_dir, "model", base_dir)
    output_dir = ensure_writable_dir(output_dir, "results", base_dir)
    device_obj = resolve_device(device)
    set_seed(seed)
    nu_candidates = load_nu_candidates(data_path, data)
    neurons = choose_neurons(nu_candidates, number_of_neurons)
    # Save this value so eval.py can use the same nu.
    train_nu = float(np.median(nu_candidates) if nu is None else nu)
    layers = [2] + [hidden_dim] * hidden_layers + [1]
    xt_resid, f_hat, ic_xt, ic_u, bc_xt, bc_u, xt_test = make_training_data(
        nc, n_test, bc_pts, ic_pts, device_obj
    )
    pinn = BurgersPINN(layers, train_nu, seed=seed).to(device_obj)
    optimizer = torch.optim.Adam(pinn.parameters(), lr=lr)
    loss_history = []
    print(f"Working directory: {Path.cwd()}")
    print(f"Using device: {device_obj}")
    print(f"Training nu: {train_nu:.8f}")
    print(f"Training epochs: {epochs}")
    for epoch in range(1, epochs + 1):
        loss = pinn.loss(xt_resid, ic_xt, ic_u, bc_xt, bc_u, f_hat)
        loss_value = float(loss.detach().cpu().item())
        loss_history.append(loss_value)
        if epoch == 1 or epoch % save_every == 0 or epoch == epochs:
            print(f"[train] epoch={epoch}/{epochs} loss={loss_value:.6e}")
        if loss_value < tol:
            print(f"[train] early stop at epoch={epoch}, loss={loss_value:.6e}")
            break
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    latest_pinn_path = os.path.join(model_dir, LATEST_PINN_NAME)
    gpt_neurons_path = os.path.join(model_dir, GPT_NEURONS_NAME)
    # Save model, GPT-PINN parameters, and training metadata.
    torch.save(pinn.state_dict(), latest_pinn_path)
    torch.save({"neurons": torch.tensor(neurons, dtype=torch.float32)}, gpt_neurons_path)
    loss_curve_path = os.path.join(output_dir, "train_loss.png")
    metrics_path = os.path.join(output_dir, "train_metrics.json")
    save_loss_curve(loss_history, loss_curve_path)
    metrics = {
        "nu": train_nu,
        "final_loss": loss_history[-1],
        "epochs_run": len(loss_history),
        "layers": layers,
        "neurons": neurons.tolist(),
        "device": str(device_obj),
        "data_path": data_path,
    }
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(f"Saved PINN model to: {latest_pinn_path}")
    print(f"Saved GPT neurons to: {gpt_neurons_path}")
    print(f"Saved loss curve to: {loss_curve_path}")
    print(f"Saved metrics to: {metrics_path}")
    display_images([loss_curve_path], show_figures=show_figures)
    return metrics


def parse_args(argv=None):
    if argv is None and in_notebook():
        argv = []
    parser = argparse.ArgumentParser(description="Standalone trainer for 1D Burgers PINN.")
    parser.add_argument("--data_path", type=str, default=DATA_PATH)
    parser.add_argument("--data", choices=["real", "simul"], default="real")
    parser.add_argument("--model_dir", type=str, default=MODEL_DIR)
    parser.add_argument("--output_dir", type=str, default=OUTPUT_DIR)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--nu", type=float, default=None)
    parser.add_argument("--nc", type=int, default=100)
    parser.add_argument("--n_test", type=int, default=100)
    parser.add_argument("--bc_pts", type=int, default=200)
    parser.add_argument("--ic_pts", type=int, default=200)
    parser.add_argument("--hidden_dim", type=int, default=20)
    parser.add_argument("--hidden_layers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=60000)
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--tol", type=float, default=2e-5)
    parser.add_argument("--number_of_neurons", type=int, default=9)
    parser.add_argument("--save_every", type=int, default=1000)
    parser.add_argument("--base_dir", type=str, default=str(BASE_DIR))
    parser.add_argument("--show_figures", action="store_true", default=None)
    args, _ = parser.parse_known_args(argv)
    return args


def main(argv=None):
    args = parse_args(argv)
    return train_burgers(
        data_path=args.data_path,
        data=args.data,
        model_dir=args.model_dir,
        output_dir=args.output_dir,
        device=args.device,
        seed=args.seed,
        nu=args.nu,
        nc=args.nc,
        n_test=args.n_test,
        bc_pts=args.bc_pts,
        ic_pts=args.ic_pts,
        hidden_dim=args.hidden_dim,
        hidden_layers=args.hidden_layers,
        epochs=args.epochs,
        lr=args.lr,
        tol=args.tol,
        number_of_neurons=args.number_of_neurons,
        save_every=args.save_every,
        base_dir=args.base_dir,
        show_figures=args.show_figures,
    )


if __name__ == "__main__":
    main()
