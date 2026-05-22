import argparse
import base64
import json
import os
import pickle
import sys
from pathlib import Path
from typing import Union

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
MODEL_DIR = "model"
OUTPUT_DIR = "results"
MODEL_NAME = "dev_dit4science_surrogate.pt"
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


def fit_linear(x, y, epochs=300, lr=0.03):
    n, d = x.shape
    out_dim = y.shape[1]
    w = np.zeros((d, out_dim), dtype=np.float32)
    b = np.zeros((1, out_dim), dtype=np.float32)
    losses = []
    for epoch in range(1, epochs + 1):
        pred = x @ w + b
        err = pred - y
        loss = float(np.mean(err * err))
        losses.append(loss)
        grad_w = (2.0 / n) * (x.T @ err)
        grad_b = (2.0 / n) * np.sum(err, axis=0, keepdims=True)
        w -= lr * grad_w.astype(np.float32)
        b -= lr * grad_b.astype(np.float32)
        if epoch == 1 or epoch % max(1, epochs // 10) == 0 or epoch == epochs:
            print(f"[train] epoch={epoch}/{epochs} loss={loss:.6e}")
    return {"w": w, "b": b, "losses": np.asarray(losses, dtype=np.float32)}


def predict(x, model):
    return x @ model["w"] + model["b"]


def save_model(path, model):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump({"w": model["w"], "b": model["b"], "losses": model.get("losses", [])}, f)


def r2_score(y_true, y_pred):
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true, axis=0, keepdims=True)) ** 2) + 1e-12)
    return 1.0 - ss_res / ss_tot


def save_loss_curve(losses, output_path):
    plt.figure(figsize=(8, 5))
    plt.plot(np.arange(1, len(losses) + 1), losses)
    plt.yscale("log")
    plt.xlabel("Epoch")
    plt.ylabel("MSE loss")
    plt.title("DEV-DiT4Science surrogate training loss")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def save_prediction_scatter(y_true, y_pred, output_path):
    names = ["pressure", "u_x", "u_y"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for i, ax in enumerate(axes):
        ax.scatter(y_true[:, i], y_pred[:, i], s=14, alpha=0.55)
        lo = min(float(y_true[:, i].min()), float(y_pred[:, i].min()))
        hi = max(float(y_true[:, i].max()), float(y_pred[:, i].max()))
        ax.plot([lo, hi], [lo, hi], "k--", linewidth=1)
        ax.set_title(names[i])
        ax.set_xlabel("Reference")
        ax.set_ylabel("Prediction")
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def save_airfoil_map(x_test, y_true, y_pred, output_path):
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    x_coord = x_test[:, 2]
    y_coord = x_test[:, 3]
    titles = ["p reference", "u_x reference", "u_y reference", "p prediction", "u_x prediction", "u_y prediction"]
    values = [y_true[:, 0], y_true[:, 1], y_true[:, 2], y_pred[:, 0], y_pred[:, 1], y_pred[:, 2]]
    for ax, title, val in zip(axes.ravel(), titles, values):
        sc = ax.scatter(x_coord, y_coord, c=val, s=16, cmap="viridis")
        ax.set_title(title)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_aspect("equal", adjustable="box")
        fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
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


def train_dev_dit(
    data_path=DATA_PATH,
    model_dir=MODEL_DIR,
    output_dir=OUTPUT_DIR,
    device="auto",
    seed=42,
    epochs=300,
    lr=0.03,
    base_dir=BASE_DIR,
    show_figures=SHOW_FIGURES,
):
    base_dir = Path(base_dir).expanduser().resolve()
    data_path = resolve_path(data_path, base_dir)
    model_dir = ensure_dir(model_dir, base_dir)
    output_dir = ensure_dir(output_dir, base_dir)
    used_device = resolve_device(device)
    ensure_simul_dataset(data_path, seed=seed)
    dataset = load_dataset(data_path)
    x_train, y_train, x_val, y_val = split_data(dataset["x"], dataset["y"])
    print(f"Using device: {used_device}")
    print(f"Training samples: {len(x_train)}, validation samples: {len(x_val)}")
    model = fit_linear(x_train, y_train, epochs=epochs, lr=lr)
    y_val_pred = predict(x_val, model)
    metrics = {
        "mode": "train",
        "device": used_device,
        "data_path": data_path,
        "epochs": epochs,
        "lr": lr,
        "final_train_loss": float(model["losses"][-1]),
        "val_mse": float(np.mean((y_val_pred - y_val) ** 2)),
        "val_mae": float(np.mean(np.abs(y_val_pred - y_val))),
        "val_r2": r2_score(y_val, y_val_pred),
        "model_path": os.path.join(model_dir, MODEL_NAME),
    }
    model_path = os.path.join(model_dir, MODEL_NAME)
    save_model(model_path, model)
    loss_path = os.path.join(output_dir, "train_loss.png")
    scatter_path = os.path.join(output_dir, "train_prediction_scatter.png")
    map_path = os.path.join(output_dir, "train_airfoil_field_map.png")
    metrics_path = os.path.join(output_dir, "train_metrics.json")
    np.save(os.path.join(output_dir, "train_loss.npy"), model["losses"])
    np.savez(os.path.join(output_dir, "train_predictions.npz"), y_true=y_val, y_pred=y_val_pred, x_val=x_val)
    save_loss_curve(model["losses"], loss_path)
    save_prediction_scatter(y_val, y_val_pred, scatter_path)
    save_airfoil_map(x_val, y_val, y_val_pred, map_path)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(f"Saved model to: {model_path}")
    print(f"Saved results to: {output_dir}")
    print(f"val_mse: {metrics['val_mse']:.8e}")
    print(f"val_r2: {metrics['val_r2']:.8f}")
    display_images([loss_path, map_path, scatter_path], show_figures)
    return metrics


def parse_args(argv=None):
    if argv is None and in_notebook():
        argv = []
    parser = argparse.ArgumentParser(description="Standalone DEV-DiT4Science trainer.")
    parser.add_argument("--data_path", type=str, default=DATA_PATH)
    parser.add_argument("--model_dir", type=str, default=MODEL_DIR)
    parser.add_argument("--output_dir", type=str, default=OUTPUT_DIR)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--lr", type=float, default=0.03)
    parser.add_argument("--base_dir", type=str, default=str(BASE_DIR))
    parser.add_argument("--show_figures", action="store_true", default=None)
    args, _ = parser.parse_known_args(argv)
    return args


def main(argv=None):
    args = parse_args(argv)
    return train_dev_dit(
        data_path=args.data_path,
        model_dir=args.model_dir,
        output_dir=args.output_dir,
        device=args.device,
        seed=args.seed,
        epochs=args.epochs,
        lr=args.lr,
        base_dir=args.base_dir,
        show_figures=args.show_figures,
    )


if __name__ == "__main__":
    main()
