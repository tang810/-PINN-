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
DATA_PATH = "data/wt_lt_big.h5"
SCALER_PATH = "data/norm_scalers_big.pkl"
OUTPUT_DIR = "results"
SHOW_FIGURES = None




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


def patch_numpy_pickle_aliases():
    try:
        import numpy.core as np_core
        import numpy.core.multiarray as np_multiarray
        import numpy.core.numeric as np_numeric
        sys.modules.setdefault("numpy._core", np_core)
        sys.modules.setdefault("numpy._core.multiarray", np_multiarray)
        sys.modules.setdefault("numpy._core.numeric", np_numeric)
    except Exception:
        pass


def load_bundle(model_path):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Missing original model file: {model_path}")
    try:
        patch_numpy_pickle_aliases()
        return torch.load(model_path, map_location="cpu", weights_only=False)
    except ModuleNotFoundError as exc:
        missing = getattr(exc, "name", str(exc))
        raise ModuleNotFoundError(
            f"Missing dependency while loading pretrained bundle: {missing}. "
            "Install runtime dependencies, for example: pip install scipy scikit-learn pandas tables"
        ) from exc
    except Exception as exc:
        raise RuntimeError(f"Failed to load pretrained bundle {model_path}: {exc}") from exc


def require_module(import_name, install_name=None):
    import importlib
    try:
        return importlib.import_module(import_name)
    except ImportError as exc:
        package = install_name or import_name
        raise ImportError(f"Missing dependency '{package}'. Install it with: pip install {package}") from exc


def load_real_arrays(data_path, scaler_path):
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Missing original data file: {data_path}")
    patch_numpy_pickle_aliases()
    pd = require_module("pandas")
    preprocessing = require_module("sklearn.preprocessing", "scikit-learn")
    MinMaxScaler = preprocessing.MinMaxScaler
    StandardScaler = preprocessing.StandardScaler

    with pd.HDFStore(data_path, "r") as store:
        df = store["data_valid"]
        try:
            constants = store.get_storer("data").attrs.constants
        except Exception:
            constants = store.get_storer("data_valid").attrs.constants
        phi_full = np.asarray(constants["phi"])

    trans_factor = (
        constants["eps_0"]
        * constants["V"]
        * constants["electrode_length"]
        * constants["t"]
        / constants["d"] ** 2
    )
    fac_fixed = constants["Vac_ground"] * trans_factor
    constants["mcoef_b"] = df["m_coef_b"].iloc[0]
    constants["kcoef_b"] = df["k_coef_b"].iloc[0]
    constants["kcoef_b3"] = df["k_coef_b3"].iloc[0]

    omega_list, y_list, wt_list, lt_list = [], [], [], []
    m_list, dkt_list, dk3t_list, c_list = [], [], [], []
    for _, row in df.iterrows():
        freq = np.asarray(row["freq"], dtype=np.float64)
        mc = np.asarray(row["m_c"], dtype=np.float64)
        omega = 2.0 * np.pi * freq
        y = mc * 1e-9 / (omega * trans_factor)
        omega_list.append(omega)
        y_list.append(y)
        wt_list.append(row["w_t"])
        lt_list.append(row["l_t"])
        mass = row["Mass"]
        m_list.append(mass)
        dkt_list.append(row["k_tt"] - row["k_e"])
        dk3t_list.append(row["k_t3"] - row["k_e3"])
        c_list.append(np.sqrt(mass * row["k_tt"]) / constants["Q"])

    scalers = {}
    wt_arr = np.asarray(wt_list).reshape(-1, 1)
    lt_arr = np.asarray(lt_list).reshape(-1, 1)
    scalers["wt"] = MinMaxScaler().fit(wt_arr)
    scalers["lt"] = MinMaxScaler().fit(lt_arr)
    wt_norm = scalers["wt"].transform(wt_arr).reshape(-1)
    lt_norm = scalers["lt"].transform(lt_arr).reshape(-1)

    m_arr = np.asarray(m_list).reshape(-1, 1)
    dkt_arr = np.asarray(dkt_list).reshape(-1, 1)
    dk3t_arr = np.asarray(dk3t_list).reshape(-1, 1)
    c_arr = np.asarray(c_list).reshape(-1, 1)
    scalers["M"] = MinMaxScaler().fit(m_arr)
    scalers["dkt"] = MinMaxScaler().fit(dkt_arr)
    scalers["dk3t"] = MinMaxScaler().fit(dk3t_arr)
    scalers["c"] = MinMaxScaler().fit(c_arr)
    m_norm = scalers["M"].transform(m_arr).reshape(-1)
    dkt_norm = scalers["dkt"].transform(dkt_arr).reshape(-1)
    dk3t_norm = scalers["dk3t"].transform(dk3t_arr).reshape(-1)
    c_norm = scalers["c"].transform(c_arr).reshape(-1)

    x_feat_raw, omega_norm_all, y_norm_all, per_sample_scalers = [], [], [], []
    for omega, y in zip(omega_list, y_list):
        y_scaled = y * 1e8
        omega_min, omega_max = np.min(omega), np.max(omega)
        y_min, y_max = np.min(y_scaled), np.max(y_scaled)
        omega_norm = (omega - omega_min) / (omega_max - omega_min + 1e-8)
        y_norm = (y_scaled - y_min) / (y_max - y_min + 1e-8)
        x_feat_raw.append([omega_min, omega_max, np.std(omega), np.mean(omega), y_min, y_max, np.std(y_scaled), np.mean(y_scaled)])
        omega_norm_all.append(omega_norm)
        y_norm_all.append(y_norm)
        per_sample_scalers.append({"omega_min": float(omega_min), "omega_max": float(omega_max), "y_min": float(y_min), "y_max": float(y_max)})

    x_feat_raw = np.asarray(x_feat_raw, dtype=np.float32)
    scalers["X_feat"] = StandardScaler().fit(x_feat_raw)
    scalers["per_sample_scalers"] = per_sample_scalers
    x_feat = scalers["X_feat"].transform(x_feat_raw).astype(np.float32)
    y_target = np.stack([wt_norm, lt_norm], axis=1).astype(np.float32)
    y_phys = np.stack([m_norm, dkt_norm, dk3t_norm, c_norm], axis=1).astype(np.float32)
    phi = list(df["phi"].values)

    return {
        "X_feat": x_feat,
        "Y_target": y_target,
        "Y_phys": y_phys,
        "phi": phi,
        "omega_norm_all": omega_norm_all,
        "y_norm_all": y_norm_all,
        "scalers": scalers,
        "phi_full": phi_full,
    }


def build_eval_loader(arrays, batch_size=64, seed=1234):
    n = len(arrays["X_feat"])
    rng = np.random.default_rng(seed)
    indices = rng.permutation(n)
    test_idx = indices[int(n * 0.8) :]
    dataset = PINNDataset(
        X_feat=arrays["X_feat"][test_idx],
        Y_target=arrays["Y_target"][test_idx],
        Y_phys=arrays["Y_phys"][test_idx],
        phi=[arrays["phi"][i] for i in test_idx],
        omega_norm_all=[arrays["omega_norm_all"][i] for i in test_idx],
        y_norm_all=[arrays["y_norm_all"][i] for i in test_idx],
    )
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


def eval_mems(
    model_path=MODEL_PATH,
    data_path=DATA_PATH,
    scaler_path=SCALER_PATH,
    output_dir=OUTPUT_DIR,
    device="auto",
    batch_size=64,
    seed=1234,
    base_dir=BASE_DIR,
    show_figures=SHOW_FIGURES,
):
    base_dir = Path(base_dir).expanduser().resolve()
    model_path = resolve_path(model_path, base_dir)
    data_path = resolve_path(data_path, base_dir)
    scaler_path = resolve_path(scaler_path, base_dir)
    output_dir = flatten_output_dir(output_dir, base_dir)
    device_obj = resolve_device(device)
    prepare_pickle_symbols()
    bundle = load_bundle(model_path)
    model = bundle.get("model") if isinstance(bundle, dict) else None
    arrays = load_real_arrays(data_path, scaler_path)
    test_loader = build_eval_loader(arrays, batch_size=batch_size, seed=seed)
    scalers = arrays["scalers"]
    loss_history = bundle.get("loss_history", {}) if isinstance(bundle, dict) else {}
    if model is None:
        model = PINNInverseMLP()
    model = model.to(device_obj)
    true_norm, pred_norm = collect_predictions(model, test_loader, device_obj)
    true_vals = inverse_targets(true_norm, scalers)
    pred_vals = inverse_targets(pred_norm, scalers)
    metrics = {
        "model_path": model_path,
        "data_path": data_path,
        "scaler_path": scaler_path,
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
    parser.add_argument("--data_path", type=str, default=DATA_PATH)
    parser.add_argument("--scaler_path", type=str, default=SCALER_PATH)
    parser.add_argument("--output_dir", type=str, default=OUTPUT_DIR)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--base_dir", type=str, default=str(BASE_DIR))
    parser.add_argument("--show_figures", action="store_true", default=None)
    args, _ = parser.parse_known_args(argv)
    return args


def main(argv=None):
    args = parse_args(argv)
    return eval_mems(
        model_path=args.model_path,
        data_path=args.data_path,
        scaler_path=args.scaler_path,
        output_dir=args.output_dir,
        device=args.device,
        batch_size=args.batch_size,
        seed=args.seed,
        base_dir=args.base_dir,
        show_figures=args.show_figures,
    )


if __name__ == "__main__":
    main()
