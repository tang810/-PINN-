
# 基于 PINN 的电子设备跌落冲击力学应力预测
## 背景介绍

手机在实际使用中不可避免会遇到跌落冲击，而边角、摄像头开孔、侧边框等位置往往是结构强度最薄弱的区域。传统做法依赖有限元软件（如 Abaqus、ANSYS）进行结构分析，但这些工具对网格划分、材料建模和前处理步骤有一定要求，且在设计初期往往缺乏精确几何与材料参数。

本案例展示如何通过 Physics-Informed Neural Networks（PINNs） 构建一个 轻量级、无网格、可快速复现 的 2D 局部应力场模拟，用于手机在边角受压（类跌落接触区域）时的弹性响应分析。
案例侧重于：方法可理解、代码可复现、结果可展示，适合作为结构力学与 PINN 入门的教学场景。


## 创新点

将 PINN 应用于“手机局部跌落应力波”这一工程教学场景，形成可复现的小型案例

使用标量等效应力波方程，在保证物理直觉的同时大幅降低实现复杂度

通过空间位置相关的 E(x,y)、$\rho$(x,y) 近似不同结构区域（边框、壳体等）的材料差异

采用 von Mises 归一化应力，方便比较不同时间截面的相对强度分布

全流程无网格、无外部数据文件，可作为手机结构抗冲击设计的早期评估工具


## 原理概述

Physics-Informed Neural Networks（PINNs）将结构力学的控制方程直接融入神经网络训练，使网络在逼近位移场时同时满足应力–应变关系与力平衡偏微分方程。

网络输入为平面坐标 (x,y)，输出为位移 (u,v)。
自动微分（AutoDiff）可得到应变 → 应力，并构建平衡方程残差

本案例展示 PINN 如何用于模拟手机边角受压导致的局部应力集中，这类场景在工程中非常常见，但公开的 PINN 示例较少，因此具有较强的教学价值。

##  1、 控制方程与变量定义：

###  瞬态标量应力波控制方程:

本案例构建 PINN 求解的 PDE 为：

$$
\rho(x,y)\ \partial_t^2 S
= E(x,y)\ \nabla^2 S + q(x,y,t)
$$

##  2、参数、属性定义：

**初始条件：**

$$
S(x,y,0) = 0, \quad S_t(x,y,0) = 0
$$

**边界条件：**

$$
\frac{\partial S}{\partial n} = 0
$$

其中：

- $\rho(x,y)$：密度
- $E(x,y)$：各材料区域的弹性模量
- $q(x,y,t)$：底部冲击体力
- $S(x,y,t)$：标量等效应力

采用标量 PDE 能保证可训练性，同时仍能抓住应力波传播的核心物理特性。


**von Mises 归一化应力：**

可视化阶段展示：

$$
S_\text{vm} = \frac{S}{\max(S)}
$$

用于比较不同时间下的相对应力强度。


**无量纲化：**

空间：

$$x^{*} = x\ L_{x}^{-1}
\qquad
y^{*} = y\ L_{y}^{-1}
$$

时间：

$$
t^{*} = t\ t_{\max}^{-1}
$$

本案例：
- $L_x = 70\ \mathrm{mm}$（手机宽度）
- $L_y = 150\ \mathrm{mm}$（手机高度）
- $t_{\max} = 10\ \mathrm{ms}$（模拟时间窗口）

应力：

$$
S^{*} = S\ S_{\mathrm{ref}}^{-1}
$$


**材料区域划分（多区域异质材料）**

| 部件      | 弹性模量 E (GPa) | 密度 ρ (kg/m³) |
| ------- | ------------ | ------------ |
| 前玻璃（屏幕） | 70           | 2500         |
| 铝合金边框   | 80           | 2700         |
| 电池      | 10           | 1800         |
| 摄像头模组   | 30           | 2300         |

网络通过区域判定函数（piecewise mask）自动切换不同区域的材料参数。



**冲击模型（底部瞬时脉冲）：**

跌落接触在底部约 7 mm 范围施加冲击体力：

$$
q(x,y,t) = A \exp\!\left(-\frac{(t - t_0)^2}{2\tau^2}\right) H(y_\text{cut} - y)
$$
参数：

- 脉冲幅度：$A = 40$
- 中心时刻：$t_0 = 1.5\ \mathrm{ms}$
- 时间宽度：$\tau = 0.5\ \mathrm{ms}$
- 冲击区域：$y_{\mathrm{cut}} = 7\ \mathrm{mm}$（靠近底部）


**运行环境与依赖：**

本 PINN 跌落冲击案例基于 **PyTorch** 构建，支持 CPU / GPU（推荐 GPU 以加速自动求导和训练）。

### ✔ Python 环境（示例）
- Python 3.10+
- CUDA 12.x（可选，用于 GPU 加速）

### ✔ 主要依赖包（含版本）
本项目采用以下核心库：

| 库 | 用途 | 版本（示例） |
|---|------|--------------|
| **PyTorch** | 神经网络 / 自动求导 / 优化器 | 2.2+ |
| **torchvision / torchaudio** |（随 PyTorch 安装） | – |
| **matplotlib** | 绘制应力分布图、手机轮廓 | 3.8+ |
| **numpy** | 数组操作 | 1.26+ |
| **tqdm** | 训练进度条（可选） | – **|**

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

```python
rho * d2S/dt2 = E * Laplace(S) + q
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

### 3.3 Loss 设计：

损失函数

$$
\mathcal{L} =
w_{\text{pde}}L_{\text{pde}} +
w_{\text{ic}}L_{\text{ic}} +
w_{\text{bc}}L_{\text{bc}}
$$

权重：

* $w_\text{pde}=1.0$
* $w_\text{ic}=10.0$
* $w_\text{bc}=1.0$

PDE 残差示意（自动微分）：

```python
S = model(x,y,t)

S_t = grad(S,t)[0]
S_tt = grad(S_t,t)[0]

S_x = grad(S,x)[0]
S_xx = grad(S_x,x)[0]
S_y = grad(S,y)[0]
S_yy = grad(S_y,y)[0]

lap = S_xx + S_yy
pde_res = rho * S_tt - E * lap - q

loss_pde = (pde_res**2).mean()
```


### 3.4  PINN 的网络结构：

```python
import torch
import torch.nn as nn

class PINN2D(nn.Module):
    """
    简单的全连接前馈网络：
    输入 : (x, y, t)
    输出 : (u_x, u_y) 或 标量应力 S(x,y,t)
    """
    def __init__(self, in_dim=3, out_dim=2, width=64, depth=5):
        super().__init__()
        layers = []
        layers.append(nn.Linear(in_dim, width))
        layers.append(nn.Tanh())
        for _ in range(depth - 1):
            layers.append(nn.Linear(width, width))
            layers.append(nn.Tanh())
        layers.append(nn.Linear(width, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x, y, t):
        # 这里做了简单的无量纲 / 归一化处理，提升训练稳定性
        x_n = x / (Lx / 2.0)           # [-1, 1]
        y_n = (y - Ly / 2.0) / (Ly/2)  # [-1, 1]
        t_n = (t - T_final/2.0) / (T_final/2.0)

        X = torch.cat([x_n, y_n, t_n], dim=1)
        return self.net(X)
```

采样策略:

| 类型              | 数量    | 特点         |
| --------------- | ----- | ---------- |
| PDE collocation | 15000 | 底部区域强化 50% |
| 初始条件 IC         | 6000  | ( t=0 ) 平面 |
| 边界条件 BC         | 2000  | 自由边界约束     |

其中：

**底部强化采样是本案例训练的关键**，用于捕捉冲击的局部强梯度。


## 4、模型训练：

```python
for it in range(max_iters):
    # PDE 残差：rho * S_tt - E * Laplace(S) - q = 0
    loss_pde = pde_residual(model, x_f, y_f, t_f, rho_f, E_f, q_f)

    # 初始条件：S(x,y,0) = 0
    S_ic = model(torch.cat([x_ic, y_ic, t_ic_zero], dim=1))
    loss_ic_S = mse(S_ic, torch.zeros_like(S_ic))

    # 初始条件：S_t(x,y,0) = 0
    S_t_ic = time_derivative(model, x_ic, y_ic, t_ic_zero)
    loss_ic_St = mse(S_t_ic, torch.zeros_like(S_t_ic))

    # 边界条件：自由边界 ∂S/∂n = 0
    loss_bc = mse(free_boundary_residual(model, x_bc, y_bc, t_bc), 0.0)

    loss = loss_pde + loss_ic_S + loss_ic_St + 0.1 * loss_bc

    loss.backward()
    optimizer.step()
    optimizer.zero_grad()

    if it % print_every == 0:
        print(
            f"Iter {it}/{max_iters} | "
            f"loss={loss.item():.3e} | "
            f"pde={loss_pde.item():.3e} | "
            f"ic_S={loss_ic_S.item():.3e} | "
            f"ic_St={loss_ic_St.item():.3e} | "
            f"bc={loss_bc.item():.3e}"
        )

典型训练结果：

```python
Iter 5000/5000 | loss=3.215e-01 | pde=2.947e-01 | ic_S=1.230e-03 | ic_St=4.870e-03 | bc=1.931e-03
Training done, model saved to: model/pinn_phone_stress.pt
```


## 5、预测绘图及成果展示：

下图展示了 PINN 模型预测的手机内部综合应力分布（工程中常用的 von Mises 指标）。
颜色经过归一化处理，用于表示“哪里受力更强、哪里更弱”。

随着时间从 0.25 ms 推进到数毫秒，可以观察到冲击力从机身底部传入、沿结构材料传播并逐渐衰减的过程。

![caseMarkdown/case_e0ba311b/viz/phone_drop_triptych.png](https://www.science42.tech/cases/caseMarkdown/case_e0ba311b/viz/phone_drop_triptych.png)

![caseMarkdown/case_e0ba311b/viz/max_stress_vs_time.png](https://www.science42.tech/cases/caseMarkdown/case_e0ba311b/viz/max_stress_vs_time.png)

**应力传播动画（GIF）**

展示 0.25–10 ms 的应力演化：

0.25 毫秒： 手机刚接触地面，受力主要集中在底部狭小区域。

1 毫秒左右： 冲击力以“波”的形式向手机内部传递，不同部件因材料差异而出现不同的受力反应。

5 毫秒： 冲击逐渐衰减，机身内部的力场变得均匀并开始消散。

![caseMarkdown/case_5dc22f47/viz/phone_drop_stress.gif](https://www.science42.tech/cases/caseMarkdown/case_5dc22f47/viz/phone_drop_stress.gif)

从可视化可以观察到：
* **冲击力最先出现在底部边缘：手机与地面接触的瞬间，底部区域承受了最大的压力。**
* **边框因为较硬，会更快、更强地把力传到机身内部，因此能看到一条从底部向上的快速传播路径。**
* **电池区域相对较软，起到了一定的缓冲作用，因此在图中呈现较低的应力。**
* **屏幕周围的应力梯度会比较明显，这是因为屏幕和边框材料不同，力在这里会发生折射和衰减。**
* **大约在 5–7 毫秒时，整机的应力达到最高；10 毫秒左右后，冲击力开始明显消散。**

总体而言，这些现象与真实手机跌落过程的主要力学特征一致，说明模型成功捕捉到了关键的冲击传播行为。

## 6、限制与问题：

本案例基于二维应力标量场方程，主要简化包括：

- **采用 2D 平面应力模型，未考虑真实手机为 3D 弹性固体（应力沿厚度方向的传播被忽略）**

- **将复杂多材料结构（玻璃、金属边框、电池、PCB）简化为均匀区域，仅通过分段 E(x,y) 近似**

- **使用标量应力 S(x,y,t) 表征整体响应，未构建完整张量应力场 σ**

- **未考虑屈服、塑性、断裂等非线性行为（模型默认为纯线弹性）**

- **边界条件使用自由边界（Neumann），未引入手机与地面接触界面行为**

这些假设显著降低了训练难度和计算成本，但会导致预测结果与真实跌落过程存在偏差。因此模型更适合作为 早期设计阶段的趋势评估工具。


## 7、工业价值：
尽管本案例是 2D 简化模型，但能展示 PINN 在结构工程中的三类价值：

早期结构方案评估：无需完整几何与网格，适用于快速探索设计趋势。

局部区域深入分析：通过无网格采样可轻松放大关键区域（如摄像头开孔）。

可嵌入轻量应用：相比 FEM，更容易部署在移动端或设计辅助工具中。

PINN 方案能与传统 FEM 协同，作为补充工具用于快速预判结构薄弱点。

##  8、总结与拓展：
本案例展示了 PINN 在手机局部跌落应力预测中的应用流程，包括 PDE 构建、边界处理、采样、训练与可视化。
尽管模型简化，但能有效体现 PINN 的无网格特性与对物理规律的直接融合。

可进一步扩展：

1. 3D 空间应力（Plane Strain / 3D Elasticity）
2. 动态跌落仿真（加入加速度项）
3. 材料非线性（塑性、接触等）
4. 与 FEM 数据融合（Hybrid PINN）

这些扩展可支持更贴近真实手机工程场景的多物理耦合模拟。

