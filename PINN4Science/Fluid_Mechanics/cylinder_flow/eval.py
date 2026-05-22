import argparse  # 命令行参数解析
import json  # 保存评估 summary
import os  # 文件与目录操作
import sys  # 判断 notebook 环境
from collections import OrderedDict  # 构造与原项目一致的网络参数名
from pathlib import Path  # 路径处理
from typing import Union  # 类型标注

import matplotlib  # 画图保存结果

if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # 绘图接口
import numpy as np  # 数组计算
import torch  # 加载和运行模型
import torch.nn as nn  # 网络模块

try:
    import torch_npu  # noqa: F401
except ImportError:
    pass

try:
    BASE_DIR = Path(__file__).resolve().parent
except NameError:
    BASE_DIR = Path.cwd()

DATA_PATH = "data/simul_cylinder_re100.mat"
MODEL_PATH = "model/cylinder_flow_quick.pth"
AUX_MODEL_PATH = "model/cylinder_flow_quick_evm.pth"
NORM_PATH = "model/cylinder_flow_norm.json"
RESULT_DIR = "results"
SHOW_FIGURES = None


class FCNet(nn.Module):
    """与训练和原项目 checkpoint 兼容的全连接网络。"""

    def __init__(self, num_ins=3, num_outs=3, num_layers=6, hidden_size=120, activation=nn.Tanh):
        super().__init__()
        layers = [num_ins] + [hidden_size] * num_layers + [num_outs]
        blocks = []
        for i in range(len(layers) - 2):
            blocks.append((f"layer_{i}", nn.Linear(layers[i], layers[i + 1])))
            blocks.append((f"activation_{i}", activation()))
        blocks.append((f"layer_{len(layers) - 2}", nn.Linear(layers[-2], layers[-1])))
        self.layers = nn.Sequential(OrderedDict(blocks))

    def forward(self, x):
        return self.layers(x)


def in_notebook():
    return "ipykernel" in sys.modules


def resolve_path(path: str, base_dir: Union[str, Path] = BASE_DIR):
    path = Path(path).expanduser()
    return str(path if path.is_absolute() else Path(base_dir) / path)


def ensure_writable_dir(path: str, fallback_name: str, base_dir: Union[str, Path] = BASE_DIR):
    target = resolve_path(path, base_dir)
    try:
        os.makedirs(target, exist_ok=True)
        probe = os.path.join(target, ".write_test")
        with open(probe, "w", encoding="utf-8") as f:
            f.write("ok")
        os.remove(probe)
        return target
    except (PermissionError, OSError) as exc:
        fallback = resolve_path(fallback_name, base_dir)
        os.makedirs(fallback, exist_ok=True)
        print(f"[warn] cannot write to {target}: {exc}")
        print(f"[warn] using fallback directory {fallback}")
        return fallback


def npu_is_available():
    return hasattr(torch, "npu") and torch.npu.is_available()


def resolve_device(device_arg="auto"):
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


def load_mat_data(data_path: str):
    try:
        import scipy.io as sio
    except Exception as exc:
        raise ImportError("scipy is required to read .mat data.") from exc
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Data file not found: {data_path}")
    data = sio.loadmat(data_path)
    return {
        "X_star": data["X_star"].astype(np.float32),
        "U_star": data["U_star"].astype(np.float32),
        "P_star": data["P_star"].astype(np.float32),
        "t": data["t"].astype(np.float32).reshape(-1),
    }


def infer_architecture(state_dict):
    weight_items = []
    for key, value in state_dict.items():
        if key.startswith("layers.layer_") and key.endswith(".weight"):
            idx = int(key.split("layer_")[1].split(".")[0])
            weight_items.append((idx, value))
    weight_items.sort(key=lambda item: item[0])
    if not weight_items:
        raise ValueError("Cannot infer FCNet architecture from checkpoint.")
    input_dim = int(weight_items[0][1].shape[1])
    output_dim = int(weight_items[-1][1].shape[0])
    hidden_size = int(weight_items[0][1].shape[0])
    num_layers = len(weight_items) - 1
    return input_dim, output_dim, num_layers, hidden_size


def load_norm(norm_path: str):
    if not os.path.exists(norm_path):
        return None, None
    with open(norm_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    mean = np.asarray(meta.get("target_mean", [[0.0, 0.0, 0.0]]), dtype=np.float32)
    std = np.asarray(meta.get("target_std", [[1.0, 1.0, 1.0]]), dtype=np.float32)
    return mean, std


def make_eval_inputs(dataset, snap: int):
    snap = min(max(1, snap), len(dataset["t"]))
    x_star = dataset["X_star"]
    u_star = dataset["U_star"][:, :, :snap]
    p_star = dataset["P_star"][:, :snap]
    t_values = dataset["t"][:snap]
    n_points = x_star.shape[0]
    x = np.tile(x_star[:, 0:1], (1, snap)).reshape(-1, 1)
    y = np.tile(x_star[:, 1:2], (1, snap)).reshape(-1, 1)
    t = np.tile(t_values.reshape(1, -1), (n_points, 1)).reshape(-1, 1)
    inputs = np.concatenate([t, x, y], axis=1).astype(np.float32)
    true = np.concatenate(
        [u_star[:, 0, :].reshape(-1, 1), u_star[:, 1, :].reshape(-1, 1), p_star.reshape(-1, 1)],
        axis=1,
    ).astype(np.float32)
    return inputs, true, x.reshape(-1), y.reshape(-1)


def save_result_figures(result_dir, x, y, true, pred):
    speed_true = np.sqrt(true[:, 0] ** 2 + true[:, 1] ** 2)
    speed_pred = np.sqrt(pred[:, 0] ** 2 + pred[:, 1] ** 2)
    p_true = true[:, 2]
    p_pred = pred[:, 2]

    def scatter(ax, values, title):
        sc = ax.scatter(x, y, c=values, s=2, cmap="jet")
        ax.set_title(title)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_aspect("equal", adjustable="box")
        plt.colorbar(sc, ax=ax, shrink=0.8)

    uvp_path = os.path.join(result_dir, "quick_result_uvp.png")
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), dpi=150)
    scatter(axes[0, 0], speed_true, "Speed True")
    scatter(axes[0, 1], speed_pred, "Speed Pred")
    scatter(axes[1, 0], p_true, "Pressure True")
    scatter(axes[1, 1], p_pred, "Pressure Pred")
    fig.tight_layout()
    fig.savefig(uvp_path)
    plt.close(fig)

    errors = [
        np.linalg.norm(true[:, 0] - pred[:, 0]) / (np.linalg.norm(true[:, 0]) + 1e-12),
        np.linalg.norm(true[:, 1] - pred[:, 1]) / (np.linalg.norm(true[:, 1]) + 1e-12),
        np.linalg.norm(true[:, 2] - pred[:, 2]) / (np.linalg.norm(true[:, 2]) + 1e-12),
    ]
    err_path = os.path.join(result_dir, "quick_error_bar.png")
    fig2, ax = plt.subplots(figsize=(6.5, 4.5), dpi=150)
    ax.bar(["u", "v", "p"], errors)
    ax.set_title("Relative L2 Error")
    ax.set_ylabel("Relative L2")
    for i, value in enumerate(errors):
        ax.text(i, value, f"{value:.3e}", ha="center", va="bottom", fontsize=9)
    fig2.tight_layout()
    fig2.savefig(err_path)
    plt.close(fig2)
    return uvp_path, err_path, errors


def display_images(paths, show_figures=None):
    if show_figures is None:
        show_figures = in_notebook()
    if not show_figures:
        return
    try:
        from IPython.display import Image, display
    except ImportError:
        return
    for path in paths:
        if os.path.exists(path):
            print(f"Display figure: {path}")
            display(Image(filename=path))


def eval_cylinder(
    data_path: str = DATA_PATH,
    model_path: str = MODEL_PATH,
    aux_model_path: str = AUX_MODEL_PATH,
    norm_path: str = NORM_PATH,
    result_dir: str = RESULT_DIR,
    device: str = "auto",
    eval_snap: int = 10,
    base_dir: Union[str, Path] = BASE_DIR,
    show_figures=SHOW_FIGURES,
):
    base_dir = Path(base_dir).expanduser().resolve()
    data_path = resolve_path(data_path, base_dir)
    model_path = resolve_path(model_path, base_dir)
    aux_model_path = resolve_path(aux_model_path, base_dir)
    norm_path = resolve_path(norm_path, base_dir)
    result_dir = ensure_writable_dir(result_dir, "results", base_dir)
    device_obj = resolve_device(device)

    dataset = load_mat_data(data_path)
    inputs, true, x, y = make_eval_inputs(dataset, eval_snap)
    state = torch.load(model_path, map_location=device_obj)
    input_dim, output_dim, num_layers, hidden_size = infer_architecture(state)
    net = FCNet(input_dim, output_dim, num_layers, hidden_size).to(device_obj)
    net.load_state_dict(state)
    net.eval()

    aux_loaded = os.path.exists(aux_model_path)
    mean, std = load_norm(norm_path)
    x_tensor = torch.tensor(inputs, dtype=torch.float32, device=device_obj)
    with torch.no_grad():
        pred = net(x_tensor).detach().cpu().numpy()
    if mean is not None and std is not None:
        pred = pred * std + mean

    pred_path = os.path.join(result_dir, "quick_prediction.npz")
    np.savez(pred_path, x=x, y=y, inputs=inputs, true=true, pred=pred)
    uvp_path, err_path, errors = save_result_figures(result_dir, x, y, true, pred)
    summary = {
        "data_path": data_path,
        "model_path": model_path,
        "aux_model_path": aux_model_path if aux_loaded else None,
        "norm_path": norm_path if mean is not None else None,
        "eval_snap": int(eval_snap),
        "relative_l2_u": float(errors[0]),
        "relative_l2_v": float(errors[1]),
        "relative_l2_p": float(errors[2]),
        "prediction_file": pred_path,
    }
    summary_path = os.path.join(result_dir, "quick_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"Working directory: {Path.cwd()}")
    print(f"Loaded data from: {data_path}")
    print(f"Loaded model from: {model_path}")
    print(f"Saved prediction to: {pred_path}")
    print(f"Saved figures to: {uvp_path}, {err_path}")
    print(f"relative_l2_u: {errors[0]:.8e}")
    print(f"relative_l2_v: {errors[1]:.8e}")
    print(f"relative_l2_p: {errors[2]:.8e}")
    display_images([uvp_path, err_path], show_figures=show_figures)
    return summary


def parse_args(argv=None):
    if argv is None and in_notebook():
        argv = []
    parser = argparse.ArgumentParser(description="Standalone eval file for cylinder flow.")
    parser.add_argument("--data_path", type=str, default=DATA_PATH)
    parser.add_argument("--model_path", type=str, default=MODEL_PATH)
    parser.add_argument("--aux_model_path", type=str, default=AUX_MODEL_PATH)
    parser.add_argument("--norm_path", type=str, default=NORM_PATH)
    parser.add_argument("--result_dir", type=str, default=RESULT_DIR)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--eval_snap", type=int, default=10)
    parser.add_argument("--base_dir", type=str, default=str(BASE_DIR))
    parser.add_argument("--show_figures", action="store_true", default=None)
    args, _ = parser.parse_known_args(argv)
    return args


def main(argv=None):
    args = parse_args(argv)
    return eval_cylinder(
        data_path=args.data_path,
        model_path=args.model_path,
        aux_model_path=args.aux_model_path,
        norm_path=args.norm_path,
        result_dir=args.result_dir,
        device=args.device,
        eval_snap=args.eval_snap,
        base_dir=args.base_dir,
        show_figures=args.show_figures,
    )


if __name__ == "__main__":
    main()
