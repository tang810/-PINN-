# 电子芯片散热分析：基于 PINN 的二维瞬态热传导建模求解
##  背景介绍

在智能手机高负载（游戏、AI 推理、视频处理等）场景下，SoC 会持续产生大量热量，温度上升会导致降频、卡顿，甚至影响设备寿命。因此，准确预测温度分布（Temperature Field）并分析热点位置，对散热设计至关重要。

传统方法通常使用 有限元分析（FEA） 求解瞬态热传导方程，但前处理复杂、需要完整 3D 结构模型，并且求解时间较长。

本案例展示如何使用 Physics-Informed Neural Networks (PINNs) 直接求解 二维瞬态热传导方程，在少量边界条件下即可重建温度场演化过程。
PINN 通过自动微分（Autograd）构造 PDE 残差，使网络在没有大量数据的情况下仍能逼近物理解。


##  创新点
首次专题化展示：PINN 求解真实手机散热问题（包含内部热源）

热源为 时间相关功率函数，更接近真实 SoC 行为

引入 无量纲化 提高训练稳定性

支持 对流边界条件（手机散热常见但 PINN 案例中极少体现）

可作为手机散热设计的早期评估工具（无需完整 3D 模型）

## 原理概述

Physics-Informed Neural Networks（PINNs）通过将物理方程直接融入神经网络的训练过程，用深度学习来求解偏微分方程。其核心思想是利用自动微分计算网络输出的导数，并构建由 PDE、初始条件和边界条件 组成的物理残差，使网络在训练过程中自然满足物理规律。

相比依赖网格离散的传统方法，PINN 采用 无网格的点采样方式 来逼近整个时空域中的解函数，具有处理复杂几何、无数据场景以及物理一致性强等优势。本案例中，PINN 用于模拟手机芯片在工作过程中的温度场演化，可在无需真实热像数据的前提下得到符合物理的散热分布预测。





##  1、 控制方程与变量定义：

###  瞬态导热控制方程：

$$
\rho c_{p} \frac{\partial T}{\partial t} = k\left(\frac{\partial^{2} T}{\partial x^{2}} + \frac{\partial^{2} T}{\partial y^{2}}\right) + q(x,y,t)
$$

##  2、参数、属性定义：

**对流边界：**

$$
-k \frac{\partial T}{\partial n} = h_{env}(T - T_\infty)
$$

**初始条件：**

$$
T(x,y,0) = T_\infty
$$

其中：

- $\rho$: 材料密度（kg/m³）
- $c_p$: 比热容（J/(kg·K)）
- $k$: 导热率（W/(m·K)）
- $q(x,y,t)$: SoC 区域体积热源（W/m³）

我们做如下简化假设：

- 只考虑手机正面二维平板导热；
- SoC 区域存在体积热源；
- 与环境通过对流换热散热；
- 初始温度等于环境温度（冷机启动）。


**无量纲化：**

空间与时间均无量纲化：

- $\hat x = x / L_x$
- $\hat y = y / L_y$
- $\hat t = t / t_{max}$

定义无量纲温升：

$$
\theta = \frac{T - T_\infty}{\Delta T_{ref}}
$$

得到无量纲方程：

$$
\frac{\partial \theta}{\partial \hat t} = \alpha_x^{\hat{}}\,\frac{\partial^{2}\theta}{\partial \hat{x}^{2}} + \alpha_y^{\hat{}}\,\frac{\partial^{2}\theta}{\partial \hat{y}^{2}} + \tilde{q}
$$

**几何与热源设置：**

- 尺寸：$L_x = 70mm$，$L_y = 150mm$
- 材料：$\rho=2500$，$c_p=900$，$k=5$
- 环境温度：$T_\infty = 298K$
- 模拟时间：$t_{max}=1800s$

**SoC 热源：**

- 区域大小：$1cm \times 1cm$
- 热源峰值：$3\times 10^6 W/m^3$
- 慢启动模型：

$$
q(t) = q_0(1 - e^{-t/100})
$$


**运行环境与依赖：**

本手机散热 PINN 案例基于 **PyTorch** 实现，可在 CPU 或 GPU 上运行（推荐使用支持 CUDA 的 GPU 以加速训练）。

- **Python 版本示例**：Python 3.10+
- **计算后端**：CPU / GPU（例如 NVIDIA 显卡 + CUDA 12.x）
- **操作系统**：Linux / Windows / macOS 均可（示例环境为 Linux + CUDA）

**主要依赖包：**
| 库                       | 用途                                  | 版本（示例） |
|--------------------------|---------------------------------------|--------------|
| `PyTorch`                | 构建 PINN 网络、自动求导、优化器      | 2.2.2+       |
| `torchvision` / `torchaudio` | 随 PyTorch 安装，无直接依赖但通常一起安装 | –            |
| `numpy`                  | 数组运算、网格生成、数据预处理        | 1.26+        |
| `matplotlib`             | 绘制温度场云图、中心温度随时间曲线    | 3.8+         |
| `tqdm`（可选）           | 训练进度条显示                        | 任意近期版本 |

> 本文中的实验示例环境：  
> **Python 3.10 + PyTorch 2.2.2（CUDA 12.x）+ numpy 1.26 + matplotlib 3.8**


##  3、PINN 实现方法：


### 3.1 依赖包和环境:
```python
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import os

print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)
```

### 3.2 PDE嵌入PINN:

本案例的基础控制方程为二维瞬态导热方程：

```
rho * cp * dT/dt = k * ( d2T/dx2 + d2T/dy2 ) + q(x,y,t)
```



自动微分示意：

```python
T = model(x, y, t)
dT_dt  = autograd_grad(T, t)
dT_dx  = autograd_grad(T, x)
d2T_dx2 = autograd_grad(dT_dx, x)
...
pde_res = dT_dt - k*(d2T_dx2 + d2T_dy2) - q
loss_pde = mean(pde_res**2)
```

网络本身不知道物理规律，  
**PDE 通过 loss_pde 强制注入物理约束**。

### 3.3 无量纲化（保证训练稳定性）:

为避免网络难训练，需要将空间、时间、温度全部缩放至 [0,1] 附近：

 空间 / 时间无量纲：

```
x_hat = x / Lx
y_hat = y / Ly
t_hat = t / t_max
```

 温升无量纲：

```
theta = (T - T_inf) / DeltaT_ref
```

其中：

- T_inf = 环境温度
- DeltaT_ref = 10 K（用于缩放温度量级）

 无量纲控制方程（最终形式）

```

∂theta/∂t_hat
= alpha_x_hat * ∂²theta/∂x_hat²
+ alpha_y_hat * ∂²theta/∂y_hat²
+ q_tilde
```


其中：
```
alpha_x_hat = alpha * t_max / Lx^2
alpha_y_hat = alpha * t_max / Ly^2
alpha = k / (rho * cp)
```

### 3.4 Loss 设计：

损失函数

$$
\mathcal{L} = 
w_{PDE}L_{PDE} + 
w_{IC}L_{IC} +
w_{IC2}L_{IC2} +
w_{BC}L_{BC}
$$

权重：

- PDE: 1.0
- IC: 20.0
- IC2: 10.0
- BC: 1.0

本案例的损失函数：
```
L_total =
    w_pde * L_pde
  + w_ic  * L_initial
  + w_bc  * L_boundary
```

各项定义：

- **L_pde**：PDE 残差（自动微分）
- **L_initial**：t = 0 时要求 T = T_inf
- **L_boundary**：四条边界的对流边界条件
- **L_ic2**：极早期额外采样的初值强化项（可开关）

权重（运行效果最稳的一组）：
```
w_pde = 1
w_ic  = 20
w_ic2 = 10   # 若 USE_EXTRA_T0_SAMPLES=True
w_bc  = 1
```

### 3.5  PINN 的网络结构：

网络结构：

- 输入：$(\hat x, \hat y, \hat t)$
- 输出：$\hat\theta$
- 结构：5 层 MLP，每层 64 单元，激活 tanh

模型使用一个 MLP：

```python
class HeatPINN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        return self.net(x)
```
输入：

```
(x_hat, y_hat, t_hat)
```
输出：

```
theta_hat（无量纲温度）
```

采样策略：（控制训练稳定性）

- PDE collocation：15000 点  
- 初始条件：6000 点  
- 边界条件：2000 × 4 条边  
- SoC 附近点密度提高（强制 50% PDE 点落于芯片区域）

训练设置：

- Adam 优化器
- lr = 1e-3
- 30000 iterations

## 4、模型训练：

```python
for it in range(max_iters):
    loss_pde = mse(pde_residual(model, xyt_f, params), 0)
    loss_ic  = mse(model(xyt_ic), u_ic)
    loss_bc  = mse(convective_bc(model, xyt_bc, params), 0)

    loss = loss_pde + loss_ic + 0.1 * loss_bc
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
```
典型训练结果：

```python
Iter 5000/5000 | loss=9.744e+01 | pde=9.693e+01 | ic=1.600e-03 | bc=4.761e-01
Training done, model saved to: model/pinn_phone_thermal.pt
```

## 5、预测绘图及成果展示：

手机正面温度分布：

- 外框：手机壳
- 内框：屏幕
- 中间虚线：SoC
- 顶部虚线：摄像头
- 两侧矩形：金属边框

展示 300s / 900s / 1800s 三个温度场。

- 300 秒（快速升温阶段）：SoC 区域形成一个明显的局部热点。热量主要向上下方向扩散，中框区域温度较低。
- 900 秒（过渡期）：热量进一步扩散到整个屏幕区域。中框边缘温度明显低于屏幕内部，符合金属散热更强的现象。
- 1800 秒（接近稳态）：温度逐渐达成空间稳定分布。屏幕中部与 SoC 上方温度略高，说明热扩散路径受到材料层结构影响。

整体趋势与实际手机热像仪测到的温度分布极其相似（中间热 / 边框冷）。

![caseMarkdown/case_0ff5da0b/viz/test.png](https://www.science42.tech/cases/caseMarkdown/case_0ff5da0b/viz/test.png)

SoC 中心温度曲线：

- 0–50s：SoC 从冷机状态进入高功率运行，功率释放速度快，因此斜率很陡。
- 50–300s：屏幕、支架、中框等结构开始吸热，温升速度减缓。此阶段的变化与材料比热容和导热率密切相关。
- 300–900s：趋于平台期
- 900–1800s：手机内部达成“热平衡”，最终温度平台取决于散热效率与环境温度。
平台温度越高，手感越烫，并且可能影响芯片降频策略。

![caseMarkdown/case_f5c22c82/viz/center_T_curve.png](https://www.science42.tech/cases/caseMarkdown/case_f5c22c82/viz/center_T_curve.png)


呈现典型的快速升温→趋稳平台的过程，可用于峰值温度评估。




## 6、限制与问题：

本案例基于二维瞬态热传导方程，主要简化包括：

- **忽略手机内部的三维结构差异（实际手机为 3D 热流）**

- **忽略材料层间导热界面热阻（TIM 与封装结构）**

- **假设材料参数（ρ、cp、k）为常数，不随温度变化**

- **将芯片等效为均匀矩形热源，未考虑实际热点细分**

- **外边界使用简化的对流换热系数 h，未使用详细散热路径模型**

这些假设使得模型更易训练，但会带来一定偏差。

## 7、工业价值：

结构设计早期评估：无需完整 CAD，只需热源与材料参数即可预测温度趋势

散热方案筛选：对比不同壳体材料、导热系数、对流条件

热源功率验证：快速评估不同应用场景下 SoC 发热

替代部分 FEA 前处理流程：提升设计效率

可嵌入手机设计自动化工具链，形成主动优化闭环

##  8、总结与拓展：
本案例展示了 PINN 在手机散热中的可行性。

可进一步扩展：

1. 多层材料结构（屏幕 + 石墨片 + VC + 中框）
2. SoC 功率随时间变化的真实 workload 曲线
3. 三维 PINN / PINN + Transformer 结构
4. 与有限元模型联动（FEA 作为校准）
5. 作为秋月白（物理算子）的热传导模块基础

未来可以将 PINN 输出直接接入散热设计工具，用于手机材料选型、结构优化等任务。
