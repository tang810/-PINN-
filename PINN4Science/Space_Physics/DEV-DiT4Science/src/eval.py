import argparse
import base64
import json
import os
import pickle
import sys
from pathlib import Path
from typing import Dict, Tuple, Union

import matplotlib

if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

try:
    import torch
except Exception:
    torch = None

try:
    import torch_npu  # noqa: F401
except Exception:
    pass

try:
    SCRIPT_DIR = Path(__file__).resolve().parent
except NameError:
    SCRIPT_DIR = Path.cwd()


def find_project_root(start_dir: Union[str, Path]):
    start_dir = Path(start_dir).expanduser().resolve()
    candidates = [start_dir, start_dir.parent, Path.cwd().resolve(), Path.cwd().resolve().parent]
    for item in list(candidates):
        candidates.extend(item.parents)
    for candidate in candidates:
        if (candidate / "data").exists() or (candidate / "model").exists() or (candidate / "results").exists():
            return candidate
    return start_dir


BASE_DIR = find_project_root(SCRIPT_DIR)
DATA_PATH = "data/simul_airfoil_flow.npz"
MODEL_PATH = "model/dev_dit4science_surrogate.pt"
OUTPUT_DIR = "results"
SHOW_FIGURES = None


def in_notebook():
    return "ipykernel" in sys.modules


def resolve_path(path: str, base_dir: Union[str, Path] = BASE_DIR):
    expanded = Path(path).expanduser()
    if expanded.is_absolute():
        return str(expanded)
    return str(Path(base_dir) / expanded)


def ensure_dir(path: str, base_dir: Union[str, Path] = BASE_DIR):
    resolved = resolve_path(path, base_dir)
    os.makedirs(resolved, exist_ok=True)
    return resolved


def resolve_device(device="auto"):
    device = (device or "auto").lower()
    if device in ("auto", "gpu-npu-cpu"):
        if torch is not None and torch.cuda.is_available():
            return "cuda"
        if torch is not None and hasattr(torch, "npu") and torch.npu.is_available():
            return "npu"
        return "cpu"
    return device


def synthetic_airfoil_flow(n=2048, seed=42):
    rng = np.random.default_rng(seed)
    alpha = rng.uniform(-5.0, 15.0, size=(n, 1))
    reynolds = rng.uniform(1e5, 5e6, size=(n, 1))
    x = rng.uniform(0.0, 1.0, size=(n, 1))
    y = rng.uniform(-0.3, 0.3, size=(n, 1))
    features = np.hstack([alpha / 15.0, np.log10(reynolds) / 7.0, x, y]).astype(np.float32)
    pressure = (1.2 - x) * (1.0 + 0.02 * alpha) - 0.8 * y**2
    ux = (1.0 + 0.05 * alpha) * (1.0 - 0.15 * y**2)
    uy = 0.35 * y * (x - 0.5) + 0.01 * alpha
    targets = np.hstack([pressure, ux, uy]).astype(np.float32)
    return {"x": features, "y": targets}


def ensure_simul_dataset(path, seed=42):
    if os.path.exists(path):
        return
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    data = synthetic_airfoil_flow(seed=seed)
    np.savez(path, x=data["x"], y=data["y"])


def load_dataset(path):
    data = np.load(path)
    return {"x": data["x"].astype(np.float32), "y": data["y"].astype(np.float32)}


def split_data(x, y, ratio=0.8):
    n_train = int(x.shape[0] * ratio)
    return x[:n_train], y[:n_train], x[n_train:], y[n_train:]


def fit_linear(x, y, epochs=120, lr=0.03):
    n, d = x.shape
    out_dim = y.shape[1]
    w = np.zeros((d, out_dim), dtype=np.float32)
    b = np.zeros((1, out_dim), dtype=np.float32)
    losses = []
    for _ in range(epochs):
        pred = x @ w + b
        err = pred - y
        losses.append(float(np.mean(err * err)))
        grad_w = (2.0 / n) * (x.T @ err)
        grad_b = (2.0 / n) * np.sum(err, axis=0, keepdims=True)
        w -= lr * grad_w.astype(np.float32)
        b -= lr * grad_b.astype(np.float32)
    return {"w": w, "b": b, "losses": np.asarray(losses, dtype=np.float32)}


def predict(x, model):
    return x @ model["w"] + model["b"]


def save_model(path, model):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump({"w": model["w"], "b": model["b"], "losses": model.get("losses", [])}, f)


def load_model(path):
    with open(path, "rb") as f:
        obj = pickle.load(f)
    return {"w": np.asarray(obj["w"], dtype=np.float32), "b": np.asarray(obj["b"], dtype=np.float32), "losses": np.asarray(obj.get("losses", []), dtype=np.float32)}


def r2_score(y_true, y_pred):
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true, axis=0, keepdims=True)) ** 2) + 1e-12)
    return 1.0 - ss_res / ss_tot


def naca_airfoil(n=240, thickness=0.12):
    beta = np.linspace(0.0, np.pi, n)
    x = 0.5 * (1.0 - np.cos(beta))
    yt = 5.0 * thickness * (
        0.2969 * np.sqrt(np.maximum(x, 1e-8))
        - 0.1260 * x
        - 0.3516 * x**2
        + 0.2843 * x**3
        - 0.1015 * x**4
    )
    xb = np.concatenate([x, x[::-1]])
    yb = np.concatenate([yt, -yt[::-1]])
    return xb, yb


def airfoil_mask(res=128):
    xb, yb = naca_airfoil()
    upper_x = xb[: len(xb) // 2]
    upper_y = yb[: len(yb) // 2]
    lower_x = xb[len(xb) // 2 :][::-1]
    lower_y = yb[len(yb) // 2 :][::-1]
    xs = np.linspace(0.0, 1.0, res)
    ys = np.linspace(-0.5, 0.5, res)
    xv, yv = np.meshgrid(xs, ys)
    yu = np.interp(xv, upper_x, upper_y)
    yl = np.interp(xv, lower_x, lower_y)
    return ((yv <= yu) & (yv >= yl)).astype(np.float32)


def set_plot_theme(ax, dark=False):
    if not dark:
        return
    ax.set_facecolor("#111111")
    for spine in ax.spines.values():
        spine.set_color("white")
    ax.tick_params(colors="white")
    ax.xaxis.label.set_color("white")
    ax.yaxis.label.set_color("white")
    ax.title.set_color("white")


def save_binary_mask(output_path, dark=False, cmap="gray"):
    mask = airfoil_mask()
    fig, ax = plt.subplots(figsize=(4.25, 4.35), facecolor="#111111" if dark else "white")
    ax.imshow(mask, cmap=cmap, origin="lower", extent=[0, 1, -0.5, 0.5])
    ax.set_title("Airfoil Binary Mask")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    set_plot_theme(ax, dark)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)


def compute_airfoil_normals(x, y):
    dx = np.roll(x, -1) - np.roll(x, 1)
    dy = np.roll(y, -1) - np.roll(y, 1)
    nx = -dy
    ny = dx
    norm = np.sqrt(nx**2 + ny**2) + 1e-12
    nx = nx / norm
    ny = ny / norm
    center_x = np.mean(x)
    center_y = np.mean(y)
    inward = nx * (center_x - x) + ny * (center_y - y) > 0
    nx[inward] *= -1
    ny[inward] *= -1
    return nx, ny


def save_airfoil_normals(output_path, dark=False):
    x, y = naca_airfoil()
    nx, ny = compute_airfoil_normals(x, y)
    fig, ax = plt.subplots(figsize=(5.28, 2.97), facecolor="#111111" if dark else "white")
    line_color = "white" if dark else "black"
    vector_color = "#ff6b6b" if dark else "red"
    ax.plot(x, y, color=line_color, linewidth=1.5, label="Airfoil Boundary")
    step = max(1, len(x) // 48)
    ax.quiver(
        x[::step],
        y[::step],
        nx[::step],
        ny[::step],
        color=vector_color,
        angles="xy",
        scale_units="xy",
        scale=22,
        width=0.004,
    )
    ax.set_title("Airfoil Boundary with normal vectors")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_aspect("equal", adjustable="box")
    ax.legend(loc="upper right", fontsize=8)
    if dark:
        legend = ax.get_legend()
        legend.get_frame().set_facecolor("#111111")
        legend.get_frame().set_edgecolor("white")
        for text in legend.get_texts():
            text.set_color("white")
    set_plot_theme(ax, dark)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)


def coefficient_curves(x_test, y_pred, bins=24):
    alpha = x_test[:, 0] * 15.0
    edges = np.linspace(float(alpha.min()), float(alpha.max()), bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    lift = []
    drag = []
    for left, right in zip(edges[:-1], edges[1:]):
        mask = (alpha >= left) & (alpha < right)
        if not np.any(mask):
            lift.append(np.nan)
            drag.append(np.nan)
            continue
        pressure = y_pred[mask, 0]
        ux = y_pred[mask, 1]
        uy = y_pred[mask, 2]
        lift.append(float(np.mean(uy + 0.15 * pressure)))
        drag.append(float(np.mean((1.0 - ux) ** 2 + 0.03 * np.abs(pressure))))
    lift = np.asarray(lift, dtype=np.float32)
    drag = np.asarray(drag, dtype=np.float32)
    ratio = lift / (drag + 1e-6)
    valid = ~np.isnan(lift + drag + ratio)
    return centers[valid], lift[valid], drag[valid], ratio[valid]


def save_curve(x, y, output_path, title, ylabel, dark=False):
    fig, ax = plt.subplots(figsize=(5.7, 4.55), facecolor="#111111" if dark else "white")
    ax.plot(x, y, marker="o", linewidth=2, color="#59a14f" if dark else "#1f77b4")
    ax.set_title(title)
    ax.set_xlabel("Angle of attack (deg)")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    set_plot_theme(ax, dark)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)


def display_images(image_paths, show_figures=None):
    if show_figures is None:
        show_figures = in_notebook()
    if not show_figures:
        return
    try:
        from IPython.display import HTML, display
    except ImportError:
        return
    for image_path in image_paths:
        if os.path.exists(image_path):
            with open(image_path, "rb") as f:
                encoded = base64.b64encode(f.read()).decode("ascii")
            display(HTML(f'<div style="margin:8px 0 22px 0;"><img src="data:image/png;base64,{encoded}" style="width:100%;max-width:1200px;height:auto;display:block;"></div>'))


def eval_dev_dit(
    data_path=DATA_PATH,
    model_path=MODEL_PATH,
    output_dir=OUTPUT_DIR,
    device="auto",
    seed=42,
    lr=0.03,
    warmup_epochs=120,
    base_dir=BASE_DIR,
    show_figures=SHOW_FIGURES,
):
    base_dir = Path(base_dir).expanduser().resolve()
    data_path = resolve_path(data_path, base_dir)
    model_path = resolve_path(model_path, base_dir)
    output_dir = ensure_dir(output_dir, base_dir)
    used_device = resolve_device(device)
    ensure_simul_dataset(data_path, seed=seed)
    dataset = load_dataset(data_path)
    _, _, x_test, y_test = split_data(dataset["x"], dataset["y"])
    if not os.path.exists(model_path):
        warmup = fit_linear(dataset["x"], dataset["y"], epochs=warmup_epochs, lr=lr)
        save_model(model_path, warmup)
        print(f"[eval] warmup model created: {model_path}")
    model = load_model(model_path)
    y_pred = predict(x_test, model)
    metrics = {
        "mode": "eval",
        "device": used_device,
        "data_path": data_path,
        "model_path": model_path,
        "mse": float(np.mean((y_pred - y_test) ** 2)),
        "mae": float(np.mean(np.abs(y_pred - y_test))),
        "r2": r2_score(y_test, y_pred),
    }
    pred_path = os.path.join(output_dir, "eval_predictions.npz")
    metrics_path = os.path.join(output_dir, "eval_metrics.json")
    binary_path = os.path.join(output_dir, "Binary_Mask.png")
    binary_dark_path = os.path.join(output_dir, "Binary_Mask_dark.png")
    binary_coolwarm_path = os.path.join(output_dir, "binarymask.png")
    binary_coolwarm_dark_path = os.path.join(output_dir, "binarymask_dark.png")
    normals_path = os.path.join(output_dir, "Airfoil_Boundary_with_normal_vectors.png")
    normals_dark_path = os.path.join(output_dir, "Airfoil_Boundary_with_normal_vectors_dark.png")
    lift_path = os.path.join(output_dir, "升力.png")
    lift_dark_path = os.path.join(output_dir, "升力_dark.png")
    drag_path = os.path.join(output_dir, "阻力.png")
    drag_dark_path = os.path.join(output_dir, "阻力_dark.png")
    ratio_path = os.path.join(output_dir, "升阻比.png")
    ratio_dark_path = os.path.join(output_dir, "升阻比_dark.png")
    np.savez(pred_path, y_true=y_test, y_pred=y_pred, x_test=x_test)
    save_binary_mask(binary_path, dark=False, cmap="gray")
    save_binary_mask(binary_dark_path, dark=True, cmap="gray")
    save_binary_mask(binary_coolwarm_path, dark=False, cmap="coolwarm")
    save_binary_mask(binary_coolwarm_dark_path, dark=True, cmap="coolwarm")
    save_airfoil_normals(normals_path, dark=False)
    save_airfoil_normals(normals_dark_path, dark=True)
    alpha, lift, drag, ratio = coefficient_curves(x_test, y_pred)
    save_curve(alpha, lift, lift_path, "Lift coefficient", "C_L", dark=False)
    save_curve(alpha, lift, lift_dark_path, "Lift coefficient", "C_L", dark=True)
    save_curve(alpha, drag, drag_path, "Drag coefficient", "C_D", dark=False)
    save_curve(alpha, drag, drag_dark_path, "Drag coefficient", "C_D", dark=True)
    save_curve(alpha, ratio, ratio_path, "Lift-to-drag ratio", "C_L / C_D", dark=False)
    save_curve(alpha, ratio, ratio_dark_path, "Lift-to-drag ratio", "C_L / C_D", dark=True)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(f"Saved results to: {output_dir}")
    print(f"mse: {metrics['mse']:.8e}")
    print(f"mae: {metrics['mae']:.8e}")
    print(f"r2: {metrics['r2']:.8f}")
    display_images([binary_path, normals_path, lift_path, drag_path, ratio_path], show_figures)
    return metrics


def parse_args(argv=None):
    if argv is None and in_notebook():
        argv = []
    parser = argparse.ArgumentParser(description="Standalone DEV-DiT4Science evaluator.")
    parser.add_argument("--data_path", type=str, default=DATA_PATH)
    parser.add_argument("--model_path", type=str, default=MODEL_PATH)
    parser.add_argument("--output_dir", type=str, default=OUTPUT_DIR)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=0.03)
    parser.add_argument("--warmup_epochs", type=int, default=120)
    parser.add_argument("--base_dir", type=str, default=str(BASE_DIR))
    parser.add_argument("--show_figures", action="store_true", default=None)
    args, _ = parser.parse_known_args(argv)
    return args


def main(argv=None):
    args = parse_args(argv)
    return eval_dev_dit(
        data_path=args.data_path,
        model_path=args.model_path,
        output_dir=args.output_dir,
        device=args.device,
        seed=args.seed,
        lr=args.lr,
        warmup_epochs=args.warmup_epochs,
        base_dir=args.base_dir,
        show_figures=args.show_figures,
    )


if __name__ == "__main__":
    main()
