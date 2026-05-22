import argparse
import os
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
    BASE_DIR = Path(__file__).resolve().parent
except NameError:
    BASE_DIR = Path.cwd()

# Default server layout:
# .
# ├── eval.py
# ├── data/real_points.npy
# ├── model/recover_model.pt
# ├── model/recover_coef.pt
# └── results/
REAL_POINTS_PATH = "data/real_points.npy"
RECOVER_MODEL_PATH = "model/recover_model.pt"
RECOVER_COEF_PATH = "model/recover_coef.pt"
OUTPUT_DIR = "results1"
# REAL_POINTS_PATH = "/mnt/minio/public/Resource/25f234a0a46a48d4a5b846184f7017ae/real_points.npy"
# RECOVER_MODEL_PATH = "/mnt/minio/public/Resource/be7cc24ce74a4f479e33ffcb072e4b83/recover_model.pt"
# RECOVER_COEF_PATH = "/mnt/minio/public/Resource/be7cc24ce74a4f479e33ffcb072e4b83/recover_coef.pt"
# OUTPUT_DIR = "results1"
SHOW_FIGURES = None  # None: show in notebook, do not show during python eval.py.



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


def resolve_output_dir(output_dir: str, base_dir: Union[str, Path] = BASE_DIR) -> str:
    requested = resolve_path(output_dir, base_dir)
    try:
        os.makedirs(requested, exist_ok=True)
        test_path = os.path.join(requested, ".write_test")
        with open(test_path, "w", encoding="utf-8") as f:
            f.write("ok")
        os.remove(test_path)
        return requested
    except (PermissionError, OSError) as exc:
        fallback = resolve_path("results", base_dir)
        os.makedirs(fallback, exist_ok=True)
        print(f"[warn] cannot write to output_dir={requested}: {exc}")
        print(f"[warn] using fallback output_dir={fallback}")
        return fallback


def resource_suffix(path: str):
    normalized = str(path).replace("\\", "/")
    if normalized.startswith("jupyterfile="):
        normalized = normalized.split("=", 1)[1]
    marker = "/Resource/"
    if marker in normalized:
        return normalized.split(marker, 1)[1]
    if normalized.startswith("Resource/"):
        return normalized.split("/", 1)[1]
    return None


def iter_existing_candidates(path: str, base_dir: Union[str, Path] = BASE_DIR):
    raw_path = str(path)
    if raw_path.startswith("jupyterfile="):
        raw_path = raw_path.split("=", 1)[1]
    expanded = Path(raw_path).expanduser()
    candidates = [expanded]

    if not expanded.is_absolute():
        candidates.extend([Path(base_dir) / raw_path, Path.cwd() / raw_path])

    suffix = resource_suffix(raw_path)
    if suffix:
        candidates.extend(
            [
                Path.home() / "public" / "Resource" / suffix,
                Path.home() / "Resource" / suffix,
                Path("/mnt/minio/Resource") / suffix,
                Path("/minio/Resource") / suffix,
                Path("/home") / Path.home().name / "public" / "Resource" / suffix,
                Path.cwd() / "Resource" / suffix,
                Path.cwd() / suffix,
            ]
        )

    seen = set()
    for candidate in candidates:
        candidate = candidate.expanduser()
        key = str(candidate)
        if key in seen:
            continue
        seen.add(key)
        try:
            exists = candidate.exists()
        except PermissionError:
            exists = False
        if exists:
            yield str(candidate)


def safe_rglob(root: Path, expected_name: str):
    try:
        yield from root.rglob(expected_name)
    except (PermissionError, OSError):
        return


def visible_resource_files():
    roots = [
        Path(BASE_DIR),
        Path.cwd(),
        Path.cwd() / "Resource",
        Path.home() / "public" / "Resource",
        Path.home() / "Resource",
        Path.home() / "minio" / "Resource",
    ]
    names = []
    for root in roots:
        try:
            if not root.exists():
                continue
            for name in ("real_points.npy", "recover_model.pt", "recover_coef.pt"):
                names.extend(str(p) for p in safe_rglob(root, name))
        except (PermissionError, OSError):
            continue
    return sorted(set(names))[:20]


def find_uploaded_file(path: str, expected_name: str, base_dir: Union[str, Path] = BASE_DIR) -> str:
    for candidate in iter_existing_candidates(path, base_dir):
        return candidate

    search_roots = [
        Path(base_dir),
        Path.cwd(),
        Path.cwd() / "Resource",
        Path.cwd().parent,
        Path.home() / "public" / "Resource",
        Path.home() / "Resource",
        Path.home() / "minio" / "Resource",
        Path("/mnt/minio/Resource"),
        Path("/minio/Resource"),
    ]

    seen_roots = set()
    for root in search_roots:
        root = root.expanduser()
        key = str(root)
        if key in seen_roots:
            continue
        try:
            exists = root.exists()
        except PermissionError:
            exists = False
        if not exists:
            continue
        seen_roots.add(key)
        matches = list(safe_rglob(root, expected_name))
        if matches:
            return str(matches[0])

    visible = visible_resource_files()
    visible_text = "\n".join(visible) if visible else "No matching resource files were visible from this notebook kernel."
    raise FileNotFoundError(
        f"Cannot find {expected_name}. Checked input path '{path}' and common notebook Resource directories.\n"
        f"Visible matching files:\n{visible_text}\n"
        f"Please set the exact filesystem path for this uploaded file."
    )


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


def warmup_device(device: torch.device) -> None:
    if device.type != "cuda":
        return
    try:
        probe = torch.ones(1, device=device, requires_grad=True)
        (probe * probe).sum().backward()
        torch.cuda.synchronize(device)
    except Exception:
        pass


def safe_torch_load(path: str, map_location):
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=map_location)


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


def recover_loss(model, coef_net, points: torch.Tensor, lambda_pde=1.1, lambda_bc=1.0, lambda_data=1.0):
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

    total = lambda_pde * loss_pde + lambda_bc * loss_bc + lambda_data * loss_data
    return total, loss_pde, loss_bc, loss_data


def infer_architecture(state_dict):
    linear_weights = [
        (name, value)
        for name, value in state_dict.items()
        if name.startswith("net.") and name.endswith(".weight") and value.ndim == 2
    ]
    if not linear_weights:
        raise ValueError("Cannot infer architecture from checkpoint.")

    linear_weights.sort(key=lambda item: int(item[0].split(".")[1]))
    input_dim = int(linear_weights[0][1].shape[1])
    hidden_dim = int(linear_weights[0][1].shape[0])
    output_dim = int(linear_weights[-1][1].shape[0])
    num_layers = len(linear_weights) - 1
    return input_dim, hidden_dim, output_dim, num_layers


def load_recover_models(model_path: str, coef_path: str, device: torch.device):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Missing checkpoint: {model_path}")
    if not os.path.exists(coef_path):
        raise FileNotFoundError(f"Missing checkpoint: {coef_path}")

    model_state = safe_torch_load(model_path, map_location=device)
    coef_state = safe_torch_load(coef_path, map_location=device)
    input_dim, hidden_dim, output_dim, num_layers = infer_architecture(model_state)

    model = PINN(input_dim, hidden_dim, output_dim, num_layers).to(device)
    coef_net = CoefNet(input_dim, hidden_dim, output_dim, num_layers).to(device)
    model.load_state_dict(model_state)
    coef_net.load_state_dict(coef_state)
    model.eval()
    coef_net.eval()
    return model, coef_net


def tensor_to_numpy(tensor: torch.Tensor) -> np.ndarray:
    return tensor.detach().cpu().numpy()


def values_to_grid(points_xy: np.ndarray, values: np.ndarray):
    x = np.round(points_xy[:, 0], 8)
    y = np.round(points_xy[:, 1], 8)
    x_unique = np.unique(x)
    y_unique = np.unique(y)
    if x_unique.size * y_unique.size != values.size:
        return None

    order = np.lexsort((y, x))
    sorted_values = values[order]
    grid = sorted_values.reshape(x_unique.size, y_unique.size).T
    return x_unique, y_unique, grid


def plot_field(ax, points_xy: np.ndarray, values: np.ndarray, title: str, cmap: str = "viridis"):
    import matplotlib.tri as mtri

    grid_data = values_to_grid(points_xy, values)
    if grid_data is None:
        triang = mtri.Triangulation(points_xy[:, 0], points_xy[:, 1])
        sc = ax.tricontourf(triang, values, levels=100, cmap=cmap)
    else:
        x_unique, y_unique, grid = grid_data
        sc = ax.imshow(
            grid,
            extent=[x_unique.min(), x_unique.max(), y_unique.min(), y_unique.max()],
            origin="lower",
            cmap=cmap,
            aspect="equal",
            interpolation="bilinear",
        )
    ax.set_title(title, fontsize=14)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_aspect("equal", adjustable="box")
    return sc


def save_two_panel(points_xy: np.ndarray, left_values: np.ndarray, right_values: np.ndarray, left_title: str, right_title: str, save_path: str) -> None:
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sc0 = plot_field(axes[0], points_xy, left_values, left_title, cmap="viridis")
    sc1 = plot_field(axes[1], points_xy, right_values, right_title, cmap="viridis")
    fig.colorbar(sc0, ax=axes[0], fraction=0.046, pad=0.04)
    fig.colorbar(sc1, ax=axes[1], fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def evaluate_fields(model, coef_net, points):
    with torch.no_grad():
        u_pred = model(points)
        tau_pred = coef_net(points)
        u_true = exact_solution(points)

    total, loss_pde, loss_bc, loss_data = recover_loss(model, coef_net, points)
    metrics = {
        "tau_mean": float(tau_pred.mean().item()),
        "tau_std": float(tau_pred.std(unbiased=False).item()),
        "tau_min": float(tau_pred.min().item()),
        "tau_max": float(tau_pred.max().item()),
        "u_mse": float(torch.mean((u_pred - u_true) ** 2).item()),
        "u_mae": float(torch.mean(torch.abs(u_pred - u_true)).item()),
        "loss_total": float(total.item()),
        "loss_pde": float(loss_pde.item()),
        "loss_bc": float(loss_bc.item()),
        "loss_data": float(loss_data.item()),
    }
    return tensor_to_numpy(u_pred).ravel(), tensor_to_numpy(tau_pred).ravel(), tensor_to_numpy(u_true).ravel(), metrics


def save_pinns_predict(points_xy, u_true, u_pred, save_path):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    abs_error = np.abs(u_pred - u_true)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    panels = [
        (u_true, "Exact u", "viridis"),
        (u_pred, "PINN predicted u", "viridis"),
        (abs_error, "Absolute error", "magma"),
    ]
    for ax, (values, title, cmap) in zip(axes, panels):
        sc = plot_field(ax, points_xy, values, title, cmap=cmap)
        fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)

    fig.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_recover_diagnostics(points_xy, tau_pred, u_pred, u_true, save_path):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    residual_proxy = u_pred - u_true

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    sc0 = plot_field(axes[0], points_xy, tau_pred, "Recovered tau(x, y)", cmap="viridis")
    fig.colorbar(sc0, ax=axes[0], fraction=0.046, pad=0.04)

    sc1 = plot_field(axes[1], points_xy, residual_proxy, "Prediction residual", cmap="coolwarm")
    fig.colorbar(sc1, ax=axes[1], fraction=0.046, pad=0.04)

    fig.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_metric_summary(metrics, tau_pred, save_path):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))

    names = ["PDE", "BC", "Data", "Total"]
    values = [metrics["loss_pde"], metrics["loss_bc"], metrics["loss_data"], metrics["loss_total"]]
    axes[0].bar(names, values, color=["#4c78a8", "#f58518", "#54a24b", "#b279a2"])
    axes[0].set_yscale("log")
    axes[0].set_title("Validation loss components")
    axes[0].set_ylabel("Loss")
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].hist(tau_pred, bins=30, color="#4c78a8", edgecolor="white")
    axes[1].axvline(metrics["tau_mean"], color="#e45756", linewidth=2, label=f"mean={metrics['tau_mean']:.4f}")
    axes[1].set_title("Recovered tau distribution")
    axes[1].set_xlabel("tau")
    axes[1].set_ylabel("Count")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(save_path, dpi=200)
    plt.close(fig)


def write_metrics(metrics, save_path):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as f:
        for key, value in metrics.items():
            f.write(f"{key}={value:.8f}\n")


def in_notebook() -> bool:
    return "ipykernel" in sys.modules


def display_result_images(image_paths, show_figures=None):
    if show_figures is None:
        show_figures = in_notebook()
    if not show_figures:
        return

    try:
        from IPython.display import HTML, display
    except ImportError:
        print("[warn] IPython is not available, skip i line image display.")
        return

    import base64

    for image_path in image_paths:
        if os.path.exists(image_path):
            with open(image_path, "rb") as f:
                encoded = base64.b64encode(f.read()).decode("ascii")
            display(
                HTML(
                    f'<div style="margin: 8px 0 22px 0;">'
                    f'<img src="data:image/png;base64,{encoded}" '
                    f'style="width: 100%; max-width: 1200px; height: auto; display: block;">'
                    f'</div>'
                )
            )


def run_eval(
    data: str = "real",
    real_points_path: str = REAL_POINTS_PATH,
    recover_model_path: str = RECOVER_MODEL_PATH,
    recover_coef_path: str = RECOVER_COEF_PATH,
    output_dir: str = OUTPUT_DIR,
    device: str = "auto",
    num_points: int = 100,
    base_dir: Union[str, Path] = BASE_DIR,
    data_path: str = None,
    model_dir: str = None,
    show_figures=SHOW_FIGURES,
):
    base_dir = Path(base_dir).expanduser().resolve()
    device_obj = resolve_device(device)
    warmup_device(device_obj)

    if data_path is not None:
        real_points_path = data_path
    if model_dir is not None:
        recover_model_path = os.path.join(model_dir, "recover_model.pt")
        recover_coef_path = os.path.join(model_dir, "recover_coef.pt")

    output_dir = resolve_output_dir(output_dir, base_dir)
    real_points_path = resolve_path(real_points_path, base_dir)
    recover_model_path = resolve_path(recover_model_path, base_dir)
    recover_coef_path = resolve_path(recover_coef_path, base_dir)

    if data == "simul":
        points = generate_points(num_points, device_obj)
    else:
        real_points_path = find_uploaded_file(real_points_path, "real_points.npy", base_dir)
        points = load_points(real_points_path, num_points, device_obj)

    recover_model_path = find_uploaded_file(recover_model_path, "recover_model.pt", base_dir)
    recover_coef_path = find_uploaded_file(recover_coef_path, "recover_coef.pt", base_dir)
    model, coef_net = load_recover_models(recover_model_path, recover_coef_path, device_obj)
    points_xy = tensor_to_numpy(points)
    u_pred, tau_pred, u_true, metrics = evaluate_fields(model, coef_net, points)

    quick_recover_path = os.path.join(output_dir, "quick_recover.png")
    pinns_predict_path = os.path.join(output_dir, "pinns_predict.png")
    gradient_descent_0_path = os.path.join(output_dir, "gradient_descent_0.png")
    gradient_descent_1_path = os.path.join(output_dir, "gradient_descent_1.png")
    metrics_path = os.path.join(output_dir, "quick_recover_metrics.txt")

    save_two_panel(
        points_xy,
        u_pred,
        tau_pred,
        "Predicted u",
        "Recovered tau(x, y)",
        quick_recover_path,
    )
    save_pinns_predict(points_xy, u_true, u_pred, pinns_predict_path)
    save_recover_diagnostics(points_xy, tau_pred, u_pred, u_true, gradient_descent_0_path)
    save_metric_summary(metrics, tau_pred, gradient_descent_1_path)
    write_metrics(metrics, metrics_path)

    display_result_images(
        [quick_recover_path, pinns_predict_path, gradient_descent_0_path, gradient_descent_1_path],
        show_figures=show_figures,
    )

    print(f"Working directory: {Path.cwd()}")
    print(f"Loaded recover model from: {recover_model_path}")
    print(f"Loaded recover coef from: {recover_coef_path}")
    print(f"Loaded points from: {real_points_path if data == 'real' else 'simulated grid'}")
    print(f"Saved figures and metrics to: {output_dir}")
    for key, value in metrics.items():
        print(f"{key}: {value:.8f}")

    return metrics


def parse_args(argv=None):
    if argv is None and "ipykernel" in sys.modules:
        argv = []

    parser = argparse.ArgumentParser(description="Evaluate PINNrever recover checkpoints and regenerate result figures.")
    parser.add_argument("--data", choices=["simul", "real"], default="real")
    parser.add_argument("--real_points_path", type=str, default=REAL_POINTS_PATH)
    parser.add_argument("--recover_model_path", type=str, default=RECOVER_MODEL_PATH)
    parser.add_argument("--recover_coef_path", type=str, default=RECOVER_COEF_PATH)
    parser.add_argument("--output_dir", type=str, default=OUTPUT_DIR)
    parser.add_argument("--device", type=str, default="auto", help="Device priority: gpu -> npu -> cpu when set to auto.")
    parser.add_argument("--num_points", type=int, default=100)
    parser.add_argument("--base_dir", type=str, default=str(BASE_DIR))
    parser.add_argument("--data_path", type=str, default=None, help="Backward-compatible alias for --real_points_path.")
    parser.add_argument("--model_dir", type=str, default=None, help="Backward-compatible alias for the directory containing both checkpoints.")
    parser.add_argument(
        "--show_figures",
        action="store_true",
        default=None,
        help="Display saved result images inline when IPython is available.",
    )
    args, _ = parser.parse_known_args(argv)
    return args


def main(argv=None):
    args = parse_args(argv)
    return run_eval(
        data=args.data,
        real_points_path=args.real_points_path,
        recover_model_path=args.recover_model_path,
        recover_coef_path=args.recover_coef_path,
        output_dir=args.output_dir,
        device=args.device,
        num_points=args.num_points,
        base_dir=args.base_dir,
        data_path=args.data_path,
        model_dir=args.model_dir,
        show_figures=args.show_figures,
    )


if __name__ == "__main__":
    main()
