import argparse
import base64
import json
import os
import sys
import types
import warnings
from pathlib import Path
from typing import Union

import matplotlib

if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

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
        if (candidate / "model").exists() or (candidate / "data").exists() or (candidate / "results").exists():
            return candidate
    return start_dir


BASE_DIR = find_project_root(SCRIPT_DIR)
MODEL_PATH = "model/wtlt_big_pinn.pt"
OUTPUT_DIR = "results"
SHOW_FIGURES = None
# BASE_DIR = find_project_root(SCRIPT_DIR)
# MODEL_PATH = "~/public/Resource/82c5a3ea44154491bdcf8edb762f06f4/wtlt_big_pinn.pt"
# OUTPUT_DIR = "results"
# SHOW_FIGURES = None


class PINNInverseMLP(nn.Module):
    def __init__(self, input_dim=8, output_dim=2, hidden_dim=128, hidden_layers=4, dropout=0.0):
        super().__init__()
        layers = [nn.Linear(input_dim, hidden_dim), nn.Tanh()]
        for _ in range(hidden_layers - 1):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.Tanh()]
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
        layers += [nn.Linear(hidden_dim, output_dim), nn.Sigmoid()]
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)


class PINNDataset(Dataset):
    def __init__(self, X_feat=None, Y_target=None, Y_phys=None, phi=None, omega_norm_all=None, y_norm_all=None):
        self.X_feat = torch.tensor(X_feat, dtype=torch.float32) if X_feat is not None else torch.empty(0, 8)
        self.Y_target = torch.tensor(Y_target, dtype=torch.float32) if Y_target is not None else torch.empty(0, 2)
        self.Y_phys = torch.tensor(Y_phys, dtype=torch.float32) if Y_phys is not None else torch.empty(len(self.X_feat), 4)
        self.phi = phi if phi is not None else [None] * len(self.X_feat)
        self.omega_norm_all = omega_norm_all if omega_norm_all is not None else [None] * len(self.X_feat)
        self.y_norm_all = y_norm_all if y_norm_all is not None else [None] * len(self.X_feat)

    def __len__(self):
        return len(self.X_feat)

    def __getitem__(self, idx):
        return {
            "X": self.X_feat[idx],
            "Y_target": self.Y_target[idx],
            "Y_phys": self.Y_phys[idx],
            "phi": self.phi[idx],
            "omega": self.omega_norm_all[idx],
            "y": self.y_norm_all[idx],
        }


def variable_length_collate(batch):
    out = {key: [item[key] for item in batch] for key in batch[0]}
    for key in ("X", "Y_target", "Y_phys"):
        out[key] = torch.stack(out[key])
    return out


def in_notebook():
    return "ipykernel" in sys.modules


def resolve_path(path: str, base_dir: Union[str, Path] = BASE_DIR):
    expanded = Path(path).expanduser()
    if expanded.is_absolute():
        return str(expanded)
    return str(Path(base_dir) / expanded)


def resolve_checkpoint_path(model_path: str, base_dir: Union[str, Path]):
    model_path_obj = Path(model_path).expanduser()
    if not model_path_obj.is_absolute():
        model_path_obj = Path(base_dir) / model_path_obj

    if model_path_obj.exists() and model_path_obj.is_dir():
        checkpoint_candidates = sorted(list(model_path_obj.glob("*.pt")) + list(model_path_obj.glob("*.pth")))
        if len(checkpoint_candidates) == 0:
            raise FileNotFoundError(f"No checkpoint (*.pt or *.pth) found in directory: {model_path_obj}")
        model_path = str(checkpoint_candidates[0])
        print(f"[info] auto-detected checkpoint: {model_path}")
        return model_path

    if model_path_obj.exists():
        return str(model_path_obj)

    search_root = Path(base_dir)
    candidates = sorted(list(search_root.rglob("*.pt")) + list(search_root.rglob("*.pth")))
    if len(candidates) > 0:
        print("\n[warn] specified checkpoint not found.")
        print(f"[warn] missing path: {model_path_obj}")
        print("\n[info] available checkpoints:\n")
        for ckpt in candidates[:20]:
            print(f"  {ckpt}")
        print("\n[info] automatically using first checkpoint.")
        return str(candidates[0])

    raise FileNotFoundError(
        f"""
Missing PINN checkpoint: {model_path_obj}

No .pt or .pth checkpoint files found under:
{search_root}

Please train the model first or specify:
--model_path xxx.pt
"""
    )


def ensure_dir(path: str, base_dir: Union[str, Path] = BASE_DIR):
    resolved = resolve_path(path, base_dir)
    os.makedirs(resolved, exist_ok=True)
    return resolved


def flatten_output_dir(path: str, base_dir: Union[str, Path] = BASE_DIR):
    resolved = Path(resolve_path(path, base_dir))
    base_dir = Path(base_dir).expanduser().resolve()
    parts_lower = [part.lower() for part in resolved.parts]
    if "results" in parts_lower:
        resolved = base_dir / "results"
    os.makedirs(resolved, exist_ok=True)
    return str(resolved)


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


def load_bundle(model_path):
    if not os.path.exists(model_path):
        return {}
    try:
        return torch.load(model_path, map_location="cpu", weights_only=False)
    except ModuleNotFoundError as exc:
        missing = getattr(exc, "name", str(exc))
        raise ModuleNotFoundError(
            f"Missing dependency while loading pretrained bundle: {missing}. "
            "Install runtime dependencies, for example: pip install scipy scikit-learn pandas tables"
        ) from exc
    except Exception as exc:
        raise RuntimeError(f"Failed to load pretrained bundle {model_path}: {exc}") from exc


def synthetic_loader(n=512, batch_size=64, seed=1234):
    rng = np.random.default_rng(seed)
    wt = rng.uniform(0.12, 0.95, n)
    lt = rng.uniform(0.10, 0.98, n)
    X = np.column_stack([
        wt,
        lt,
        wt * lt,
        wt**2,
        lt**2,
        np.sin(np.pi * wt),
        np.cos(np.pi * lt),
        wt / (lt + 1e-4),
    ]).astype(np.float32)
    X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-8)
    Y = np.column_stack([wt, lt]).astype(np.float32)
    dataset = PINNDataset(X_feat=X, Y_target=Y, Y_phys=np.zeros((n, 4), dtype=np.float32))
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=variable_length_collate)


def prepare_pickle_symbols():
    main_mod = sys.modules.get("__main__")
    if main_mod is None:
        main_mod = types.ModuleType("__main__")
        sys.modules["__main__"] = main_mod
    main_mod.PINNInverseMLP = PINNInverseMLP
    main_mod.PINNDataset = PINNDataset
    main_mod.variable_length_collate = variable_length_collate


def collect_predictions(model, loader, device):
    true_all, pred_all = [], []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            x = batch["X"].to(device)
            y = batch["Y_target"].detach().cpu().numpy()
            pred = model(x).detach().cpu().numpy()
            true_all.append(y)
            pred_all.append(pred)
    return np.vstack(true_all), np.vstack(pred_all)


def inverse_targets(values, scalers):
    if isinstance(scalers, dict) and "wt" in scalers and "lt" in scalers:
        wt = scalers["wt"].inverse_transform(values[:, 0:1]).reshape(-1)
        lt = scalers["lt"].inverse_transform(values[:, 1:2]).reshape(-1)
        return np.column_stack([wt, lt])
    return values


def save_loss_curve(loss_history, output_path):
    plt.figure(figsize=(8, 5))
    if isinstance(loss_history, dict):
        plotted = False
        for key, value in loss_history.items():
            arr = np.asarray(value).reshape(-1)
            if arr.size:
                plt.plot(arr, label=str(key))
                plotted = True
        if plotted:
            plt.legend()
        else:
            plt.plot([0.0])
    else:
        arr = np.asarray(loss_history).reshape(-1)
        plt.plot(arr if arr.size else [0.0])
    plt.yscale("log")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training loss")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def save_error_heatmap(true_vals, pred_vals, output_path):
    error = np.sqrt(np.sum((pred_vals - true_vals) ** 2, axis=1))
    heatmap, xedges, yedges = np.histogram2d(true_vals[:, 0], true_vals[:, 1], bins=40, weights=error)
    counts, _, _ = np.histogram2d(true_vals[:, 0], true_vals[:, 1], bins=[xedges, yedges])
    avg_error = np.divide(heatmap, counts, out=np.zeros_like(heatmap), where=counts > 0)
    plt.figure(figsize=(7, 5))
    plt.imshow(avg_error.T, origin="lower", aspect="auto", extent=[xedges[0], xedges[-1], yedges[0], yedges[-1]], cmap="magma_r")
    plt.colorbar(label="Mean error")
    plt.xlabel("True wt")
    plt.ylabel("True lt")
    plt.title("Geometry inverse error heatmap")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def save_distribution(true_vals, pred_vals, output_path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].hist(true_vals[:, 0], bins=30, density=True, alpha=0.55, label="True wt")
    axes[0].hist(pred_vals[:, 0], bins=30, density=True, alpha=0.55, label="Pred wt")
    axes[0].set_title("wt distribution")
    axes[0].legend()
    axes[1].hist(true_vals[:, 1], bins=30, density=True, alpha=0.55, label="True lt")
    axes[1].hist(pred_vals[:, 1], bins=30, density=True, alpha=0.55, label="Pred lt")
    axes[1].set_title("lt distribution")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def save_beam_comparison(true_vals, pred_vals, output_path):
    idx = np.linspace(0, len(true_vals) - 1, min(16, len(true_vals))).astype(int)
    fig, ax = plt.subplots(figsize=(10, 5))
    for i, sample_idx in enumerate(idx):
        y0 = i
        tw, tl = true_vals[sample_idx]
        pw, pl = pred_vals[sample_idx]
        ax.add_patch(plt.Rectangle((0, y0 - 0.25), tl, 0.22, fill=False, edgecolor="black", linewidth=1.2))
        ax.add_patch(plt.Rectangle((0, y0 + 0.03), pl, 0.22, fill=False, edgecolor="tab:red", linewidth=1.2))
        ax.text(max(tl, pl) * 1.02, y0 - 0.04, f"wt {tw:.3g}/{pw:.3g}", va="center", fontsize=8)
    ax.set_ylim(-1, len(idx))
    ax.set_xlabel("lt")
    ax.set_yticks([])
    ax.set_title("Cantilever geometry comparison: black=true, red=pred")
    ax.grid(True, axis="x", alpha=0.25)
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


def eval_mems(model_path=MODEL_PATH, output_dir=OUTPUT_DIR, device="auto", base_dir=BASE_DIR, show_figures=SHOW_FIGURES):
    base_dir = Path(base_dir).expanduser().resolve()
    model_path = resolve_checkpoint_path(model_path, base_dir)
    output_dir = flatten_output_dir(output_dir, base_dir)
    device_obj = resolve_device(device)
    prepare_pickle_symbols()
    bundle = load_bundle(model_path)
    model = bundle.get("model") if isinstance(bundle, dict) else None
    test_loader = bundle.get("test_loader") if isinstance(bundle, dict) else None
    scalers = bundle.get("scalers", {}) if isinstance(bundle, dict) else {}
    loss_history = bundle.get("loss_history", {}) if isinstance(bundle, dict) else {}
    if model is None:
        model = PINNInverseMLP()
    if test_loader is None:
        test_loader = synthetic_loader()
    model = model.to(device_obj)
    true_norm, pred_norm = collect_predictions(model, test_loader, device_obj)
    true_vals = inverse_targets(true_norm, scalers)
    pred_vals = inverse_targets(pred_norm, scalers)
    metrics = {
        "model_path": model_path if os.path.exists(model_path) else "synthetic_untrained_fallback",
        "samples": int(len(true_vals)),
        "wt_mae": float(np.mean(np.abs(pred_vals[:, 0] - true_vals[:, 0]))),
        "lt_mae": float(np.mean(np.abs(pred_vals[:, 1] - true_vals[:, 1]))),
        "wt_rmse": float(np.sqrt(np.mean((pred_vals[:, 0] - true_vals[:, 0]) ** 2))),
        "lt_rmse": float(np.sqrt(np.mean((pred_vals[:, 1] - true_vals[:, 1]) ** 2))),
    }
    loss_path = os.path.join(output_dir, "1_loss_curve_data.png")
    heatmap_path = os.path.join(output_dir, "2_error_heatmap.png")
    dist_path = os.path.join(output_dir, "3_distribution_comparison.png")
    beam_path = os.path.join(output_dir, "4_beam_comparison.png")
    metrics_path = os.path.join(output_dir, "eval_metrics.json")
    save_loss_curve(loss_history, loss_path)
    save_error_heatmap(true_vals, pred_vals, heatmap_path)
    save_distribution(true_vals, pred_vals, dist_path)
    save_beam_comparison(true_vals, pred_vals, beam_path)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(f"Saved results to: {output_dir}")
    for key, value in metrics.items():
        print(f"{key}: {value}")
    display_images([loss_path, heatmap_path, dist_path, beam_path], show_figures)
    return metrics


def parse_args(argv=None):
    if argv is None and in_notebook():
        argv = []
    parser = argparse.ArgumentParser(description="Standalone MEMS wt/lt inverse evaluator.")
    parser.add_argument("--model_path", type=str, default=MODEL_PATH)
    parser.add_argument("--output_dir", type=str, default=OUTPUT_DIR)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--base_dir", type=str, default=str(BASE_DIR))
    parser.add_argument("--show_figures", action="store_true", default=None)
    args, _ = parser.parse_known_args(argv)
    return args


def main(argv=None):
    args = parse_args(argv)
    return eval_mems(args.model_path, args.output_dir, args.device, args.base_dir, args.show_figures)


if __name__ == "__main__":
    main()
