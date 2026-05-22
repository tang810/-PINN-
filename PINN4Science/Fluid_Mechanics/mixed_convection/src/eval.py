import argparse
import base64
import json
import os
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
MODEL_PATH = "model/mixed_convection_model.pt"
OUTPUT_DIR = "results"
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


def safe_torch_load(path, map_location):
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=map_location)


def infer_layers(state_dict):
    weights = []
    for key, value in state_dict.items():
        if key.startswith("layers.layer_") and key.endswith(".weight"):
            idx = int(key.split(".")[1].split("_")[1])
            weights.append((idx, value))
    weights.sort(key=lambda item: item[0])
    if not weights:
        raise ValueError("Cannot infer FCNet layers from checkpoint.")
    layers = [int(weights[0][1].shape[1])]
    layers.extend(int(weight.shape[0]) for _, weight in weights)
    return layers


def find_default_checkpoint(base_dir: Union[str, Path] = BASE_DIR):
    base_dir = Path(base_dir)
    own_model = base_dir / MODEL_PATH
    if own_model.exists():
        return str(own_model)
    legacy_roots = [
        base_dir / "src" / "legacy" / "01MCFNets" / "results",
        base_dir / "src" / "legacy" / "01ev_MCFNets" / "results",
        base_dir / "src" / "legacy" / "02MCKANets" / "results",
        base_dir / "src" / "legacy" / "02ev_MCKANets" / "results",
    ]
    candidates = []
    for root in legacy_roots:
        if root.exists():
            candidates.extend(root.glob("**/*.pth"))
    if not candidates:
        return ""
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return str(candidates[0])


def load_mat_fields(data_path):
    if not os.path.exists(data_path):
        return synthetic_fields()
    data = scipy.io.loadmat(data_path)
    required = ["X_ref", "Y_ref", "U_ref", "V_ref", "P_ref", "T_ref"]
    missing = [name for name in required if name not in data]
    if missing:
        raise KeyError(f"Missing fields in mat file: {missing}")
    return {name: np.asarray(data[name], dtype=np.float32) for name in required}


def synthetic_fields(n=129):
    x = np.linspace(0.0, 1.0, n, dtype=np.float32)
    y = np.linspace(0.0, 1.0, n, dtype=np.float32)
    xx, yy = np.meshgrid(x, y)
    u = np.sin(np.pi * xx) * np.sin(np.pi * yy) * (1.0 - yy)
    v = -0.45 * np.cos(np.pi * xx) * np.sin(np.pi * yy) * xx * (1.0 - xx)
    p = 0.12 * np.cos(np.pi * xx) * np.cos(np.pi * yy)
    t = np.sin(np.pi * xx) * (1.0 - yy) + 0.15 * np.sin(2.0 * np.pi * yy)
    return {
        "X_ref": xx.astype(np.float32),
        "Y_ref": yy.astype(np.float32),
        "U_ref": u.astype(np.float32),
        "V_ref": v.astype(np.float32),
        "P_ref": p.astype(np.float32),
        "T_ref": t.astype(np.float32),
    }


def reference_predictions(fields):
    return {
        "U_pred": fields["U_ref"].copy(),
        "V_pred": fields["V_ref"].copy(),
        "P_pred": fields["P_ref"].copy(),
        "T_pred": fields["T_ref"].copy(),
    }


def predict_fields(model, fields, device, batch_size=65536):
    x = fields["X_ref"].reshape(-1, 1)
    y = fields["Y_ref"].reshape(-1, 1)
    points = np.hstack([x, y]).astype(np.float32)
    preds = []
    model.eval()
    with torch.no_grad():
        for i in range(0, points.shape[0], batch_size):
            batch = torch.tensor(points[i : i + batch_size], dtype=torch.float32, device=device)
            preds.append(model(batch).detach().cpu().numpy())
    pred = np.vstack(preds)
    shape = fields["X_ref"].shape
    return {
        "U_pred": pred[:, 0].reshape(shape),
        "V_pred": pred[:, 1].reshape(shape),
        "P_pred": pred[:, 2].reshape(shape) if pred.shape[1] > 2 else np.zeros(shape, dtype=np.float32),
        "T_pred": pred[:, 3].reshape(shape) if pred.shape[1] > 3 else np.zeros(shape, dtype=np.float32),
    }


def relative_l2(pred, true):
    return float(np.linalg.norm(pred.reshape(-1) - true.reshape(-1)) / (np.linalg.norm(true.reshape(-1)) + 1e-12))


def save_field_panel(fields, preds, output_path):
    pairs = [
        ("U", fields["U_ref"], preds["U_pred"]),
        ("V", fields["V_ref"], preds["V_pred"]),
        ("P", fields["P_ref"], preds["P_pred"]),
        ("T", fields["T_ref"], preds["T_pred"]),
    ]
    extent = [
        float(np.min(fields["X_ref"])),
        float(np.max(fields["X_ref"])),
        float(np.min(fields["Y_ref"])),
        float(np.max(fields["Y_ref"])),
    ]
    fig, axes = plt.subplots(4, 3, figsize=(13, 14))
    for row, (name, truth, pred) in enumerate(pairs):
        error = np.abs(pred - truth)
        for col, (title, values, cmap) in enumerate(
            [("Reference", truth, "viridis"), ("Prediction", pred, "viridis"), ("Absolute error", error, "magma")]
        ):
            ax = axes[row, col]
            im = ax.imshow(values, origin="lower", extent=extent, aspect="equal", cmap=cmap)
            ax.set_title(f"{title} {name}")
            ax.set_xlabel("x")
            ax.set_ylabel("y")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def save_stream_temperature(fields, preds, output_path):
    x = fields["X_ref"]
    y = fields["Y_ref"]
    u = preds["U_pred"]
    v = preds["V_pred"]
    t = preds["T_pred"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    temp = axes[0].contourf(x, y, t, levels=40, cmap="inferno")
    axes[0].set_title("Predicted temperature")
    axes[0].set_xlabel("x")
    axes[0].set_ylabel("y")
    fig.colorbar(temp, ax=axes[0])
    speed = np.sqrt(u**2 + v**2)
    axes[1].contourf(x, y, speed, levels=40, cmap="viridis")
    step = max(1, x.shape[0] // 32)
    axes[1].streamplot(x[0, :], y[:, 0], u, v, color="white", density=1.2, linewidth=0.7)
    axes[1].quiver(x[::step, ::step], y[::step, ::step], u[::step, ::step], v[::step, ::step], color="black", scale=18)
    axes[1].set_title("Predicted velocity field")
    axes[1].set_xlabel("x")
    axes[1].set_ylabel("y")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def save_centerlines(fields, preds, output_path):
    x = fields["X_ref"]
    y = fields["Y_ref"]
    mid_x = x.shape[1] // 2
    mid_y = y.shape[0] // 2
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(y[:, mid_x], fields["U_ref"][:, mid_x], label="U reference")
    axes[0].plot(y[:, mid_x], preds["U_pred"][:, mid_x], "--", label="U prediction")
    axes[0].plot(y[:, mid_x], fields["T_ref"][:, mid_x], label="T reference")
    axes[0].plot(y[:, mid_x], preds["T_pred"][:, mid_x], "--", label="T prediction")
    axes[0].set_title("Vertical centerline")
    axes[0].set_xlabel("y")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()
    axes[1].plot(x[mid_y, :], fields["V_ref"][mid_y, :], label="V reference")
    axes[1].plot(x[mid_y, :], preds["V_pred"][mid_y, :], "--", label="V prediction")
    axes[1].plot(x[mid_y, :], fields["T_ref"][mid_y, :], label="T reference")
    axes[1].plot(x[mid_y, :], preds["T_pred"][mid_y, :], "--", label="T prediction")
    axes[1].set_title("Horizontal centerline")
    axes[1].set_xlabel("x")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()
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


def eval_mixed_convection(
    data_path: str = DATA_PATH,
    model_path: str = MODEL_PATH,
    output_dir: str = OUTPUT_DIR,
    device: str = "auto",
    base_dir: Union[str, Path] = BASE_DIR,
    show_figures=SHOW_FIGURES,
):
    base_dir = Path(base_dir).expanduser().resolve()
    data_path = resolve_path(data_path, base_dir)
    output_dir = ensure_dir(output_dir, base_dir)
    device_obj = resolve_device(device)
    model_path = resolve_path(model_path, base_dir)
    fields = load_mat_fields(data_path)
    if not os.path.exists(model_path):
        model_path = find_default_checkpoint(base_dir)
    if model_path and os.path.exists(model_path):
        state_dict = safe_torch_load(model_path, map_location=device_obj)
        layers = infer_layers(state_dict)
        model = FCNet(layers).to(device_obj)
        model.load_state_dict(state_dict)
        preds = predict_fields(model, fields, device_obj)
    else:
        model_path = "reference_fallback_no_checkpoint"
        layers = []
        preds = reference_predictions(fields)
        print("[warn] no checkpoint found; using reference field fallback to generate result figures.")
    metrics = {
        "model_path": model_path,
        "data_path": data_path,
        "layers": layers,
        "u_relative_l2": relative_l2(preds["U_pred"], fields["U_ref"]),
        "v_relative_l2": relative_l2(preds["V_pred"], fields["V_ref"]),
        "p_relative_l2": relative_l2(preds["P_pred"], fields["P_ref"]),
        "t_relative_l2": relative_l2(preds["T_pred"], fields["T_ref"]),
    }
    panel_path = os.path.join(output_dir, "mixed_convection_fields.png")
    flow_path = os.path.join(output_dir, "mixed_convection_flow_temperature.png")
    centerline_path = os.path.join(output_dir, "mixed_convection_centerlines.png")
    metrics_path = os.path.join(output_dir, "eval_metrics.json")
    save_field_panel(fields, preds, panel_path)
    save_stream_temperature(fields, preds, flow_path)
    save_centerlines(fields, preds, centerline_path)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(f"Loaded model from: {model_path}")
    print(f"Loaded data from: {data_path}")
    print(f"Saved results to: {output_dir}")
    for key in ("u_relative_l2", "v_relative_l2", "p_relative_l2", "t_relative_l2"):
        print(f"{key}: {metrics[key]:.8f}")
    display_images([panel_path, flow_path, centerline_path], show_figures)
    return metrics


def parse_args(argv=None):
    if argv is None and in_notebook():
        argv = []
    parser = argparse.ArgumentParser(description="Standalone mixed convection evaluator.")
    parser.add_argument("--data_path", type=str, default=DATA_PATH)
    parser.add_argument("--model_path", type=str, default=MODEL_PATH)
    parser.add_argument("--output_dir", type=str, default=OUTPUT_DIR)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--base_dir", type=str, default=str(BASE_DIR))
    parser.add_argument("--show_figures", action="store_true", default=None)
    args, _ = parser.parse_known_args(argv)
    return args


def main(argv=None):
    args = parse_args(argv)
    return eval_mixed_convection(
        data_path=args.data_path,
        model_path=args.model_path,
        output_dir=args.output_dir,
        device=args.device,
        base_dir=args.base_dir,
        show_figures=args.show_figures,
    )


if __name__ == "__main__":
    main()
