import argparse
import base64
import json
import os
import random
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Union

import matplotlib

if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.io
import torch
import torch.nn as nn

try:
    import torch_npu  # noqa: F401
except ImportError:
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
        if (candidate / "data").exists() and (candidate / "results").exists():
            return candidate
    return start_dir


BASE_DIR = find_project_root(SCRIPT_DIR)
DATA_PATH = "src/legacy/01MCFNets/data/cavity_Re2000Pr0.71Ri0.1_256.mat"
MODEL_DIR = "model"
OUTPUT_DIR = "results"
MODEL_NAME = "mixed_convection_model.pt"
SHOW_FIGURES = None


class FCNet(nn.Module):
    def __init__(self, layers, activation=nn.Tanh):
        super().__init__()
        items = []
        for i in range(len(layers) - 2):
            items.append((f"layer_{i}", nn.Linear(layers[i], layers[i + 1])))
            items.append((f"activation_{i}", activation()))
        items.append((f"layer_{len(layers) - 2}", nn.Linear(layers[-2], layers[-1])))
        self.layers = nn.Sequential(OrderedDict(items))

    def forward(self, x):
        return self.layers(x)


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


def npu_is_available():
    return hasattr(torch, "npu") and torch.npu.is_available()


def resolve_device(device: str = "auto"):
    device = (device or "auto").lower()
    if device in ("auto", "gpu-npu-cpu"):
        if torch.cuda.is_available():
            return torch.device("cuda")
        if npu_is_available():
            return torch.device("npu")
        return torch.device("cpu")
    if device.startswith("cuda") and torch.cuda.is_available():
        return torch.device(device)
    if device.startswith("npu") and npu_is_available():
        return torch.device(device)
    return torch.device("cpu")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if npu_is_available():
        torch.npu.manual_seed_all(seed)


def load_training_arrays(data_path, max_points=None, seed=1234):
    data = load_or_make_fields(data_path)
    x = np.asarray(data["X_ref"], dtype=np.float32).reshape(-1, 1)
    y = np.asarray(data["Y_ref"], dtype=np.float32).reshape(-1, 1)
    u = np.asarray(data["U_ref"], dtype=np.float32).reshape(-1, 1)
    v = np.asarray(data["V_ref"], dtype=np.float32).reshape(-1, 1)
    p = np.asarray(data["P_ref"], dtype=np.float32).reshape(-1, 1)
    t = np.asarray(data["T_ref"], dtype=np.float32).reshape(-1, 1)
    inputs = np.hstack([x, y])
    targets = np.hstack([u, v, p, t])
    if max_points is not None and max_points > 0 and max_points < inputs.shape[0]:
        rng = np.random.default_rng(seed)
        idx = rng.choice(inputs.shape[0], size=max_points, replace=False)
        inputs = inputs[idx]
        targets = targets[idx]
    return inputs, targets


def load_or_make_fields(data_path):
    if os.path.exists(data_path):
        data = scipy.io.loadmat(data_path)
        required = ["X_ref", "Y_ref", "U_ref", "V_ref", "P_ref", "T_ref"]
        if all(name in data for name in required):
            return data
    n = 129
    x = np.linspace(0.0, 1.0, n, dtype=np.float32)
    y = np.linspace(0.0, 1.0, n, dtype=np.float32)
    xx, yy = np.meshgrid(x, y)
    return {
        "X_ref": xx.astype(np.float32),
        "Y_ref": yy.astype(np.float32),
        "U_ref": (np.sin(np.pi * xx) * np.sin(np.pi * yy) * (1.0 - yy)).astype(np.float32),
        "V_ref": (-0.45 * np.cos(np.pi * xx) * np.sin(np.pi * yy) * xx * (1.0 - xx)).astype(np.float32),
        "P_ref": (0.12 * np.cos(np.pi * xx) * np.cos(np.pi * yy)).astype(np.float32),
        "T_ref": (np.sin(np.pi * xx) * (1.0 - yy) + 0.15 * np.sin(2.0 * np.pi * yy)).astype(np.float32),
    }


def make_batches(n, batch_size, rng):
    indices = np.arange(n)
    rng.shuffle(indices)
    for start in range(0, n, batch_size):
        yield indices[start : start + batch_size]


def save_loss_curve(loss_history, output_path):
    plt.figure(figsize=(8, 5))
    plt.plot(np.arange(1, len(loss_history) + 1), loss_history)
    plt.yscale("log")
    plt.xlabel("Epoch")
    plt.ylabel("MSE loss")
    plt.title("Mixed convection supervised training loss")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def save_quick_prediction(model, data_path, device, output_path, n_plot=128):
    data = load_or_make_fields(data_path)
    x = np.asarray(data["X_ref"], dtype=np.float32)
    y = np.asarray(data["Y_ref"], dtype=np.float32)
    u_true = np.asarray(data["U_ref"], dtype=np.float32)
    t_true = np.asarray(data["T_ref"], dtype=np.float32)
    if x.shape[0] > n_plot:
        step = max(1, x.shape[0] // n_plot)
        x = x[::step, ::step]
        y = y[::step, ::step]
        u_true = u_true[::step, ::step]
        t_true = t_true[::step, ::step]
    points = np.stack([x.reshape(-1), y.reshape(-1)], axis=1).astype(np.float32)
    model.eval()
    with torch.no_grad():
        pred = model(torch.tensor(points, dtype=torch.float32, device=device)).detach().cpu().numpy()
    u_pred = pred[:, 0].reshape(x.shape)
    t_pred = pred[:, 3].reshape(x.shape)
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    items = [
        ("U reference", u_true, "viridis"),
        ("U prediction", u_pred, "viridis"),
        ("T reference", t_true, "inferno"),
        ("T prediction", t_pred, "inferno"),
    ]
    extent = [float(x.min()), float(x.max()), float(y.min()), float(y.max())]
    for ax, (title, values, cmap) in zip(axes.ravel(), items):
        im = ax.imshow(values, origin="lower", extent=extent, cmap=cmap)
        ax.set_title(title)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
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
            display(HTML(f'<div style="margin:8px 0 22px 0;"><img src="data:image/png;base64,{encoded}" style="width:100%;max-width:1100px;height:auto;display:block;"></div>'))


def train_mixed_convection(
    data_path: str = DATA_PATH,
    model_dir: str = MODEL_DIR,
    output_dir: str = OUTPUT_DIR,
    device: str = "auto",
    seed: int = 1234,
    hidden_size: int = 120,
    layers: int = 4,
    epochs: int = 2000,
    lr: float = 1e-3,
    batch_size: int = 8192,
    max_points: int = 40000,
    base_dir: Union[str, Path] = BASE_DIR,
    show_figures=SHOW_FIGURES,
):
    base_dir = Path(base_dir).expanduser().resolve()
    data_path = resolve_path(data_path, base_dir)
    model_dir = ensure_dir(model_dir, base_dir)
    output_dir = ensure_dir(output_dir, base_dir)
    device_obj = resolve_device(device)
    set_seed(seed)
    inputs, targets = load_training_arrays(data_path, max_points=max_points, seed=seed)
    model = FCNet([2] + [hidden_size] * layers + [4]).to(device_obj)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    rng = np.random.default_rng(seed)
    loss_history = []
    print(f"Using device: {device_obj}")
    print(f"Training samples: {inputs.shape[0]}")
    print(f"Epochs: {epochs}")
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for idx in make_batches(inputs.shape[0], batch_size, rng):
            xb = torch.tensor(inputs[idx], dtype=torch.float32, device=device_obj)
            yb = torch.tensor(targets[idx], dtype=torch.float32, device=device_obj)
            pred = model(xb)
            loss = loss_fn(pred, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu().item()))
        epoch_loss = float(np.mean(losses))
        loss_history.append(epoch_loss)
        if epoch == 1 or epoch % max(1, epochs // 10) == 0 or epoch == epochs:
            print(f"[train] epoch={epoch}/{epochs} loss={epoch_loss:.6e}")
    model_path = os.path.join(model_dir, MODEL_NAME)
    loss_path = os.path.join(output_dir, "train_loss.png")
    pred_path = os.path.join(output_dir, "train_quick_prediction.png")
    summary_path = os.path.join(output_dir, "train_summary.json")
    torch.save(model.state_dict(), model_path)
    save_loss_curve(loss_history, loss_path)
    save_quick_prediction(model, data_path, device_obj, pred_path)
    summary = {
        "model_path": model_path,
        "data_path": data_path,
        "final_loss": loss_history[-1],
        "epochs_run": len(loss_history),
        "hidden_size": hidden_size,
        "layers": layers,
        "samples": int(inputs.shape[0]),
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"Saved model to: {model_path}")
    print(f"Saved results to: {output_dir}")
    display_images([loss_path, pred_path], show_figures)
    return summary


def parse_args(argv=None):
    if argv is None and in_notebook():
        argv = []
    parser = argparse.ArgumentParser(description="Standalone mixed convection trainer.")
    parser.add_argument("--data_path", type=str, default=DATA_PATH)
    parser.add_argument("--model_dir", type=str, default=MODEL_DIR)
    parser.add_argument("--output_dir", type=str, default=OUTPUT_DIR)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--hidden_size", type=int, default=120)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=2000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch_size", type=int, default=8192)
    parser.add_argument("--max_points", type=int, default=40000)
    parser.add_argument("--base_dir", type=str, default=str(BASE_DIR))
    parser.add_argument("--show_figures", action="store_true", default=None)
    args, _ = parser.parse_known_args(argv)
    return args


def main(argv=None):
    args = parse_args(argv)
    return train_mixed_convection(
        data_path=args.data_path,
        model_dir=args.model_dir,
        output_dir=args.output_dir,
        device=args.device,
        seed=args.seed,
        hidden_size=args.hidden_size,
        layers=args.layers,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        max_points=args.max_points,
        base_dir=args.base_dir,
        show_figures=args.show_figures,
    )


if __name__ == "__main__":
    main()
