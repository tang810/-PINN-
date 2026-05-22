import argparse
import json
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
        if (candidate / "model").exists() or (candidate / "data").exists():
            return candidate
    return start_dir


# # Default paths relative to the detected project directory.
# BASE_DIR = find_base_dir(SCRIPT_DIR)
# MODEL_PATH = "model/latest_pinn.pt"
# GPT_NEURONS_PATH = "model/gpt_neurons.pt"
# TRAIN_METRICS_PATH = "results/train_metrics.json"
# OUTPUT_DIR = "results"
# SHOW_FIGURES = None

# Default paths relative to the detected project directory.
BASE_DIR = find_base_dir(SCRIPT_DIR)
MODEL_PATH = "~/public/Resource/5321ac61d1184b85894e7d1947ee2aec/latest_pinn.pt"
GPT_NEURONS_PATH = "~/public/Resource/5321ac61d1184b85894e7d1947ee2aec/gpt_neurons.pt"
TRAIN_METRICS_PATH = "results/train_metrics.json"
OUTPUT_DIR = "results"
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


def in_notebook():
    return "ipykernel" in sys.modules


def resolve_path(path: str, base_dir: Union[str, Path] = BASE_DIR):
    expanded = Path(path).expanduser()
    if expanded.is_absolute():
        return str(expanded)
    return str(Path(base_dir) / expanded)


def ensure_writable_dir(path: str, fallback_name: str, base_dir: Union[str, Path] = BASE_DIR):
    requested = resolve_path(path, base_dir)
    requested_path = Path(requested)
    if requested_path.name.lower() == "figures" and requested_path.parent.name.lower() == "results":
        requested = str(requested_path.parent)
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


def infer_layers_from_state_dict(state_dict):
    weight_items = []
    for key, value in state_dict.items():
        if key.startswith("linears.") and key.endswith(".weight"):
            index = int(key.split(".")[1])
            weight_items.append((index, value))
    weight_items.sort(key=lambda item: item[0])
    if not weight_items:
        raise ValueError("Cannot infer PINN layers from checkpoint.")
    layers = [int(weight_items[0][1].shape[1])]
    layers.extend(int(weight.shape[0]) for _, weight in weight_items)
    return layers


def safe_torch_load(path, map_location):
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=map_location)


def load_training_nu(metrics_path):
    if not metrics_path or not os.path.exists(metrics_path):
        return None
    try:
        with open(metrics_path, "r", encoding="utf-8") as f:
            metrics = json.load(f)
        if "nu" in metrics:
            return float(metrics["nu"])
    except Exception as exc:
        print(f"[warn] failed to read training nu from {metrics_path}: {exc}")
    return None


def make_test_grid(n_test, device):
    x = torch.linspace(-1.0, 1.0, n_test, device=device)
    t = torch.linspace(0.0, 1.0, n_test, device=device)
    xx, tt = torch.meshgrid(x, t, indexing="ij")
    xt = torch.stack([xx.reshape(-1), tt.reshape(-1)], dim=1)
    return xt.requires_grad_(True), xx.detach().cpu().numpy(), tt.detach().cpu().numpy()


def compute_residual(model, xt):
    u = model(xt)
    # PDE residual: u_t + u * u_x - nu * u_xx.
    u_xt = autograd.grad(
        u, xt, torch.ones_like(u), create_graph=True, retain_graph=True
    )[0]
    u_x = u_xt[:, 0:1]
    u_t = u_xt[:, 1:2]
    u_x_grad = autograd.grad(
        u_x, xt, torch.ones_like(u_x), create_graph=True, retain_graph=True
    )[0]
    u_xx = u_x_grad[:, 0:1]
    residual = u_t + u * u_x - model.nu * u_xx
    return residual


def save_field_plot(values, xx, tt, output_path, title, cmap="viridis"):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.figure(figsize=(7, 5))
    plt.imshow(values, extent=[0, 1, -1, 1], origin="lower", aspect="auto", cmap=cmap)
    plt.colorbar(label="value")
    plt.xlabel("t")
    plt.ylabel("x")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def save_profile_plot(values, x_values, output_path, title):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.figure(figsize=(7, 5))
    time_indices = [0, values.shape[1] // 4, values.shape[1] // 2, -1]
    for idx in time_indices:
        t_label = idx / (values.shape[1] - 1) if idx >= 0 else 1.0
        plt.plot(x_values, values[:, idx], label=f"t={t_label:.2f}")
    plt.xlabel("x")
    plt.ylabel("u")
    plt.title(title)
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


def eval_burgers(
    model_path: str = MODEL_PATH,
    gpt_neurons_path: str = GPT_NEURONS_PATH,
    train_metrics_path: str = TRAIN_METRICS_PATH,
    output_dir: str = OUTPUT_DIR,
    device: str = "auto",
    nu: float = None,
    n_test: int = 100,
    base_dir: Union[str, Path] = BASE_DIR,
    show_figures=SHOW_FIGURES,
):
    # Read model files from the project root, write results beside this script.
    base_dir = Path(base_dir).expanduser().resolve()
    model_path = resolve_path(model_path, base_dir)
    gpt_neurons_path = resolve_path(gpt_neurons_path, base_dir)
    train_metrics_path = resolve_path(train_metrics_path, base_dir)
    output_dir = ensure_writable_dir(output_dir, "results", base_dir)
    device_obj = resolve_device(device)
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Missing PINN checkpoint: {model_path}")
    state_dict = safe_torch_load(model_path, map_location=device_obj)
    layers = infer_layers_from_state_dict(state_dict)
    neurons = None
    if os.path.exists(gpt_neurons_path):
        neurons_obj = safe_torch_load(gpt_neurons_path, map_location="cpu")
        neurons = neurons_obj.get("neurons", None) if isinstance(neurons_obj, dict) else None
        if neurons is not None:
            neurons = neurons.detach().cpu().numpy().reshape(-1)
    training_nu = load_training_nu(train_metrics_path)
    # Keep eval nu consistent with train.py when metrics are available.
    if nu is not None:
        eval_nu = float(nu)
        nu_source = "argument"
    elif training_nu is not None:
        eval_nu = float(training_nu)
        nu_source = train_metrics_path
    elif neurons is not None and len(neurons) > 0:
        eval_nu = float(np.median(neurons))
        nu_source = gpt_neurons_path
    else:
        eval_nu = 0.1
        nu_source = "default=0.1"
    model = BurgersPINN(layers, eval_nu).to(device_obj)
    model.load_state_dict(state_dict)
    model.eval()
    xt, xx, tt = make_test_grid(n_test, device_obj)
    with torch.no_grad():
        u_pred = model(xt).detach().cpu().numpy().reshape(n_test, n_test)
    residual = compute_residual(model, xt).detach().cpu().numpy().reshape(n_test, n_test)
    x_values = xx[:, 0]
    soln_path = os.path.join(output_dir, f"pinn_solution_nu_{eval_nu:.4f}.png")
    resid_path = os.path.join(output_dir, f"pde_residual_nu_{eval_nu:.4f}.png")
    profile_path = os.path.join(output_dir, f"solution_profiles_nu_{eval_nu:.4f}.png")
    metrics_path = os.path.join(output_dir, "eval_metrics.json")
    save_field_plot(u_pred, xx, tt, soln_path, f"PINN solution u(x,t), nu={eval_nu:.4f}", cmap="viridis")
    save_field_plot(np.abs(residual), xx, tt, resid_path, f"Absolute PDE residual, nu={eval_nu:.4f}", cmap="magma")
    save_profile_plot(u_pred, x_values, profile_path, f"Solution profiles, nu={eval_nu:.4f}")
    metrics = {
        "nu": eval_nu,
        "nu_source": nu_source,
        "layers": layers,
        "model_path": model_path,
        "gpt_neurons_path": gpt_neurons_path,
        "neurons": None if neurons is None else neurons.tolist(),
        "u_min": float(np.nanmin(u_pred)),
        "u_max": float(np.nanmax(u_pred)),
        "u_mean": float(np.nanmean(u_pred)),
        "residual_mse": float(np.nanmean(residual**2)),
        "residual_mae": float(np.nanmean(np.abs(residual))),
    }
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(f"Working directory: {Path.cwd()}")
    print(f"Loaded PINN model from: {model_path}")
    print(f"Using nu={eval_nu:.8f} from: {nu_source}")
    print(f"Loaded GPT neurons from: {gpt_neurons_path if neurons is not None else 'not available'}")
    print(f"Saved solution figure to: {soln_path}")
    print(f"Saved residual figure to: {resid_path}")
    print(f"Saved profile figure to: {profile_path}")
    print(f"Saved metrics to: {metrics_path}")
    print(f"residual_mse: {metrics['residual_mse']:.8e}")
    print(f"residual_mae: {metrics['residual_mae']:.8e}")
    display_images([soln_path, resid_path, profile_path], show_figures=show_figures)
    return metrics


def parse_args(argv=None):
    if argv is None and in_notebook():
        argv = []
    parser = argparse.ArgumentParser(description="Standalone evaluator for 1D Burgers PINN.")
    parser.add_argument("--model_path", type=str, default=MODEL_PATH)
    parser.add_argument("--gpt_neurons_path", type=str, default=GPT_NEURONS_PATH)
    parser.add_argument("--train_metrics_path", type=str, default=TRAIN_METRICS_PATH)
    parser.add_argument("--output_dir", type=str, default=OUTPUT_DIR)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--nu", type=float, default=None)
    parser.add_argument("--n_test", type=int, default=100)
    parser.add_argument("--base_dir", type=str, default=str(BASE_DIR))
    parser.add_argument("--show_figures", action="store_true", default=None)
    args, _ = parser.parse_known_args(argv)
    return args


def main(argv=None):
    args = parse_args(argv)
    return eval_burgers(
        model_path=args.model_path,
        gpt_neurons_path=args.gpt_neurons_path,
        train_metrics_path=args.train_metrics_path,
        output_dir=args.output_dir,
        device=args.device,
        nu=args.nu,
        n_test=args.n_test,
        base_dir=args.base_dir,
        show_figures=args.show_figures,
    )


if __name__ == "__main__":
    main()
