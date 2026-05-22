import argparse  # 命令行参数解析，支持 python train.py
import json  # 保存训练指标和配置
import os  # 路径与目录操作
import random  # 固定 Python 随机种子
import sys  # 判断 notebook 环境
from collections import OrderedDict  # 保持 checkpoint 参数名与原项目一致
from pathlib import Path  # 更稳健地处理路径
from typing import Union  # 路径类型标注

import matplotlib  # 绘图保存训练曲线

if "ipykernel" not in sys.modules:  # 服务器命令行运行时使用无界面后端
    matplotlib.use("Agg")  # 防止无显示器环境下绘图失败
import matplotlib.pyplot as plt  # 画图接口
import numpy as np  # 数值计算和数组处理
import torch  # PyTorch 训练模型
import torch.nn as nn  # 神经网络模块

try:  # 如果服务器有昇腾 NPU，这里会注册 torch.npu
    import torch_npu  # noqa: F401
except ImportError:  # 没有 NPU 环境也可以正常运行
    pass

try:
    BASE_DIR = Path(__file__).resolve().parent  # 脚本所在目录
except NameError:
    BASE_DIR = Path.cwd()  # notebook 中没有 __file__ 时使用当前目录

DATA_PATH = "data/simul_cylinder_re100.mat"  # 默认训练数据
MODEL_DIR = "model"  # 默认模型目录
RESULT_DIR = "results"  # 默认结果目录
MAIN_MODEL_NAME = "cylinder_flow_quick.pth"  # 主网络权重文件
AUX_MODEL_NAME = "cylinder_flow_quick_evm.pth"  # 辅助网络权重文件
SHOW_FIGURES = None  # notebook 自动显示，命令行默认不显示


class FCNet(nn.Module):
    """与原项目 src/net.py 参数命名兼容的全连接网络。"""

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


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if npu_is_available():
        torch.npu.manual_seed_all(seed)


def load_mat_data(data_path: str):
    """读取 cylinder flow 的 .mat 数据，并整理成监督训练样本。"""
    try:
        import scipy.io as sio
    except Exception as exc:
        raise ImportError("scipy is required to read .mat data.") from exc

    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Data file not found: {data_path}")

    data = sio.loadmat(data_path)
    x_star = data["X_star"].astype(np.float32)  # N x 2
    u_star = data["U_star"].astype(np.float32)  # N x 2 x T
    p_star = data["P_star"].astype(np.float32)  # N x T
    t_star = data["t"].astype(np.float32).reshape(-1)  # T

    n_points, _, n_time = u_star.shape
    x = np.tile(x_star[:, 0:1], (1, n_time)).reshape(-1, 1)
    y = np.tile(x_star[:, 1:2], (1, n_time)).reshape(-1, 1)
    t = np.tile(t_star.reshape(1, -1), (n_points, 1)).reshape(-1, 1)
    u = u_star[:, 0, :].reshape(-1, 1)
    v = u_star[:, 1, :].reshape(-1, 1)
    p = p_star.reshape(-1, 1)

    inputs = np.concatenate([t, x, y], axis=1).astype(np.float32)
    targets = np.concatenate([u, v, p], axis=1).astype(np.float32)
    return {"inputs": inputs, "targets": targets, "x_star": x_star, "u_star": u_star, "p_star": p_star, "t_star": t_star}


def standardize_targets(targets: torch.Tensor):
    mean = targets.mean(dim=0, keepdim=True)
    std = targets.std(dim=0, keepdim=True).clamp_min(1e-6)
    return (targets - mean) / std, mean, std


def save_loss_curve(history, save_path: str):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.figure(figsize=(8, 5))
    plt.semilogy(history, label="normalized MSE")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Cylinder flow training loss")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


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


def train_cylinder(
    data_path: str = DATA_PATH,
    model_dir: str = MODEL_DIR,
    result_dir: str = RESULT_DIR,
    device: str = "auto",
    seed: int = 42,
    epochs: int = 3000,
    batch_size: int = 8192,
    lr: float = 1e-3,
    layers: int = 6,
    hidden_size: int = 120,
    layers_aux: int = 6,
    hidden_size_aux: int = 20,
    max_samples: int = 120000,
    print_every: int = 100,
    base_dir: Union[str, Path] = BASE_DIR,
    show_figures=SHOW_FIGURES,
):
    base_dir = Path(base_dir).expanduser().resolve()
    data_path = resolve_path(data_path, base_dir)
    model_dir = ensure_writable_dir(model_dir, "model", base_dir)
    result_dir = ensure_writable_dir(result_dir, "results", base_dir)
    device_obj = resolve_device(device)
    set_seed(seed)

    dataset = load_mat_data(data_path)
    x_np = dataset["inputs"]
    y_np = dataset["targets"]
    if max_samples and len(x_np) > max_samples:
        idx_np = np.random.choice(len(x_np), max_samples, replace=False)
        x_np = x_np[idx_np]
        y_np = y_np[idx_np]

    x_train = torch.tensor(x_np, dtype=torch.float32, device=device_obj)
    y_train = torch.tensor(y_np, dtype=torch.float32, device=device_obj)
    y_norm, y_mean, y_std = standardize_targets(y_train)

    net = FCNet(3, 3, layers, hidden_size).to(device_obj)
    net_aux = FCNet(3, 1, layers_aux, hidden_size_aux).to(device_obj)
    optimizer = torch.optim.Adam(list(net.parameters()) + list(net_aux.parameters()), lr=lr)
    mse = nn.MSELoss()
    history = []
    n = x_train.shape[0]

    print(f"Working directory: {Path.cwd()}")
    print(f"Using device: {device_obj}")
    print(f"Loaded data from: {data_path}")
    print(f"Training samples: {n}, epochs: {epochs}, batch_size: {batch_size}")

    for epoch in range(1, epochs + 1):
        idx = torch.randint(0, n, (min(batch_size, n),), device=device_obj)
        pred = net(x_train[idx])
        aux = net_aux(x_train[idx])
        velocity_mag = torch.sqrt(torch.sum(y_norm[idx, :2] ** 2, dim=1, keepdim=True) + 1e-12)
        loss_main = mse(pred, y_norm[idx])
        loss_aux = 0.01 * mse(aux, velocity_mag)
        loss = loss_main + loss_aux

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        history.append(float(loss.detach().cpu()))

        if epoch == 1 or epoch % print_every == 0 or epoch == epochs:
            print(f"[train] epoch={epoch}/{epochs} loss={history[-1]:.6e}")

    main_path = os.path.join(model_dir, MAIN_MODEL_NAME)
    aux_path = os.path.join(model_dir, AUX_MODEL_NAME)
    torch.save(net.state_dict(), main_path)
    torch.save(net_aux.state_dict(), aux_path)

    metadata = {
        "data_path": data_path,
        "layers": layers,
        "hidden_size": hidden_size,
        "layers_aux": layers_aux,
        "hidden_size_aux": hidden_size_aux,
        "target_mean": y_mean.detach().cpu().numpy().tolist(),
        "target_std": y_std.detach().cpu().numpy().tolist(),
        "epochs": epochs,
        "final_loss": history[-1],
    }
    metrics_path = os.path.join(result_dir, "train_metrics.json")
    loss_path = os.path.join(result_dir, "train_loss.png")
    norm_path = os.path.join(model_dir, "cylinder_flow_norm.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    with open(norm_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    save_loss_curve(history, loss_path)

    print(f"Saved main model to: {main_path}")
    print(f"Saved aux model to: {aux_path}")
    print(f"Saved normalization metadata to: {norm_path}")
    print(f"Saved training metrics to: {metrics_path}")
    display_images([loss_path], show_figures=show_figures)
    return metadata


def parse_args(argv=None):
    if argv is None and in_notebook():
        argv = []
    parser = argparse.ArgumentParser(description="Standalone train file for cylinder flow.")
    parser.add_argument("--data_path", type=str, default=DATA_PATH)
    parser.add_argument("--model_dir", type=str, default=MODEL_DIR)
    parser.add_argument("--result_dir", type=str, default=RESULT_DIR)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=3000)
    parser.add_argument("--batch_size", type=int, default=8192)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument("--hidden_size", type=int, default=120)
    parser.add_argument("--layers_aux", type=int, default=6)
    parser.add_argument("--hidden_size_aux", type=int, default=20)
    parser.add_argument("--max_samples", type=int, default=120000)
    parser.add_argument("--print_every", type=int, default=100)
    parser.add_argument("--base_dir", type=str, default=str(BASE_DIR))
    parser.add_argument("--show_figures", action="store_true", default=None)
    args, _ = parser.parse_known_args(argv)
    return args


def main(argv=None):
    args = parse_args(argv)
    return train_cylinder(
        data_path=args.data_path,
        model_dir=args.model_dir,
        result_dir=args.result_dir,
        device=args.device,
        seed=args.seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        layers=args.layers,
        hidden_size=args.hidden_size,
        layers_aux=args.layers_aux,
        hidden_size_aux=args.hidden_size_aux,
        max_samples=args.max_samples,
        print_every=args.print_every,
        base_dir=args.base_dir,
        show_figures=args.show_figures,
    )


if __name__ == "__main__":
    main()
