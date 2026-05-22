<!-- 
text: "基于物理信息神经网络的等离子体控制方程反演"
area: "等离子体动力学中的双流不稳定性可通过Vlasov方程建模。本项目采用PINN反演分布函数与电场演化，同时识别未知方程参数。"
tags: ["Vlasov", "等离子体", "双流不稳定性", "参数识别"]
-->

# PINN-Vlasov：等离子体双流不稳定性建模

## 项目概述

Vlasov 方程是描述无碰撞等离子体动力学行为的核心偏微分方程，其演化过程受到粒子速度、空间位置及电场等多因素耦合影响。传统数值方法在处理高维度、长时间尺度等离子体系统时面临精度与稳定性挑战。

本项目基于**物理信息神经网络（Physics-Informed Neural Networks, PINNs）**，通过将 Vlasov 方程直接嵌入网络训练目标中，实现对电子双流不稳定性现象的模拟与未知控制参数（$\lambda_1, \lambda_2$）反演。

项目所求解的控制方程为：

$$
\frac{\partial f}{\partial t}+\lambda_1 \cdot v \cdot \frac{\partial f}{\partial x}+\lambda_2 \cdot E \cdot \frac{\partial f}{\partial v}=0
$$

| ![](https://www.science42.tech/cases/caseMarkdown/VlasovEquation_Myh/viz/two_stream_instability.jpg) | 
| :-----------------------------------: | 
|          **Fig.1** 双流不稳定性演化图          

* **Fig.1**：展示了电子双流系统中的初始条件与演化过程，两束相向运动的电子流在电场作用下发生不稳定耦合图例


> 🧠 **说明**：本项目不仅拟合了分布函数 $f(t,x,v)$ 与电场 $E(t,x)$，还通过端到端学习同时反演控制方程参数，从而为无监督场景下的动力学建模提供一种新思路。


## 环境与依赖

- Python ≥3.8
- PyTorch ≥1.12
- NumPy ≥1.21

<!-- 保留 -->
以上依赖可通过 `requirements.txt` 一键安装：

```bash
pip install -r requirements.txt
```

## 快速安装

```bash
# 建议使用虚拟环境
conda create -n PINN-Vlasov python=3.9
conda activate PINN-Vlasov
pip install -r requirements.txt
```

---

在本教程的 Notebook 中，我们将逐步定义所需函数并构造基于纯物理约束的 PINNs 网络模型。请在 **Jupyter Notebook** 中依次运行以下代码块：

#### 代码单元 1：导入必要库 & 设置设备

```python
import torch
import torch.nn as nn
import numpy as np
import os
from collections import OrderedDict

# 设置设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")
```


## 数学基础背景

1872 年，Ludwig Boltzmann 提出了著名的 $H$ 定理，建立了从微观粒子动力学出发描述气体宏观行为的理论框架。他提出的 Boltzmann 方程用于刻画粒子在位置-速度空间中的分布函数 $f(t, \mathbf{r}, \mathbf{v})$ 随时间演化的规律：

$$
\frac{\partial f}{\partial t}+\mathbf{v} \cdot \nabla_{\mathbf{r}} f+\frac{\mathbf{F}}{m} \cdot \nabla_{\mathbf{v}} f=\left( \frac{\partial f}{\partial t} \right)_{\text{collision}}
$$

该方程右侧的碰撞积分项刻画了粒子之间的相互作用。然而，在足够稀薄或高温的等离子体系统中，粒子间碰撞可忽略，此时 Boltzmann 方程退化为无碰撞形式，即 Vlasov 方程：

$$
\frac{\partial f}{\partial t} + \mathbf{v} \cdot \nabla_{\mathbf{r}} f + \frac{q}{m} (\mathbf{E} + \mathbf{v} \times \mathbf{B}) \cdot \nabla_{\mathbf{v}} f = 0
$$

在本项目中，我们考虑的是一维周期边界情形下的简化形式，其控制方程写作：

$$
\frac{\partial f}{\partial t}+\lambda_1 \cdot v \cdot \frac{\partial f}{\partial x}+\lambda_2 \cdot E(t, x) \cdot \frac{\partial f}{\partial v}=0
$$

其中：
- $f(t, x, v)$：电子分布函数；
- $E(t, x)$：自洽电场；
- $x$ 为空间坐标，$v$ 为速度；
- $\lambda_1$ 理论值为 $1$，$\lambda_2$ 理论值为归一化电荷质量比 $-1$。

我们建模的物理场景为**双流不稳定性（Two-Stream Instability）**，即两股速度相反的电子流与静止离子背景形成的不稳定结构，是等离子体中最基本的集体行为之一。Vlasov 方程可有效模拟该类现象中分布函数的演化及非线性反馈。



## 物理信息神经网络建模

在 PINN 框架中，我们通过引入物理约束残差项，将 Vlasov 控制方程嵌入神经网络训练流程中，实现对分布函数 $f$ 与电场 $E$ 的预测与方程参数的联合识别。

网络输入为 $(t, x, v)$，输出为 $(f, E)$，即：

$$
\left(t, x, v\right) \longrightarrow \left(f(t, x, v), E(t, x)\right)
$$

同时，引入两个待学习的参数 $\lambda_1, \lambda_2$，对应 Vlasov 方程中的空间传输项与电场加速项的系数。

### 网络输出结构

#### 代码单元 2：通过 `net_f` 函数定义输出
```python
def net_f(self, t, x, v):
    result = self.dnn(torch.cat([t, x, v], dim=1))
    f = result[:, 0:1]
    E = result[:, 1:2]
    return f, E
```


### 控制方程残差构造

我们通过 PyTorch 的自动微分功能，构造 Vlasov 方程的残差项：

$$
g(t, x, v) = \frac{\partial f}{\partial t} + \lambda_1 \cdot v \cdot \frac{\partial f}{\partial x} + \lambda_2 \cdot E(t, x) \cdot \frac{\partial f}{\partial v}
$$

具体实现如下：

#### 代码单元 3：构造残差方程
```python
def net_g(self, t, x, v):
    f, E = self.net_f(t, x, v)
    f_t = torch.autograd.grad(f, t, grad_outputs=torch.ones_like(f), retain_graph=True, create_graph=True)[0]
    f_x = torch.autograd.grad(f, x, grad_outputs=torch.ones_like(f), retain_graph=True, create_graph=True)[0]
    f_v = torch.autograd.grad(f, v, grad_outputs=torch.ones_like(f), retain_graph=True, create_graph=True)[0]
    g = f_t + self.lambda_1 * v * f_x + self.lambda_2 * E * f_v
    return g
```

上述物理残差 $g(t,x,v)$ 被作为物理损失 $\mathcal{L}_{\text{PDE}}$ 的核心组成部分，用于监督训练过程，使网络预测解严格满足 Vlasov 方程。

---

### 参数反演机制

网络中引入两个可学习参数 $\lambda_1$ 与 $\lambda_2$：

#### 代码单元 4：参数反演
```python
self.lambda_1 = torch.nn.Parameter(torch.tensor([0.0], requires_grad=True).to(device))
self.lambda_2 = torch.nn.Parameter(torch.tensor([0.0], requires_grad=True).to(device))
```

它们将在训练过程中随着损失下降自动更新，从而实现对控制方程中未知物理常数的识别。


## 模型训练与评估

PINN 模型的训练目标是最小化总损失函数，该损失结合了以下三部分：

1. 分布函数预测误差 $\mathcal{L}_f$
2. 电场预测误差 $\mathcal{L}_E$
3. 控制方程残差 $\mathcal{L}_{\text{PDE}}$

总损失函数定义如下：

$$
\mathcal{L}_{\text{total}} = \alpha \cdot \mathcal{L}_{\text{PDE}} + \beta \cdot \mathcal{L}_f + \gamma \cdot \mathcal{L}_E
$$

其中，$\alpha, \beta, \gamma$ 为损失加权系数，默认设置为 $1$。

### 训练过程实现

网络通过如下迭代方式进行训练：

#### 代码单元 5：训练函数

```python
def train(self, nIter):
    for epoch in range(nIter):
        f_pred, E_pred = self.net_f(self.t, self.x, self.v)
        g_pred = self.net_g(self.t, self.x, self.v)

        loss_f = torch.mean((self.f - f_pred) ** 2)
        loss_E = torch.mean((self.E - E_pred) ** 2)
        loss_g = torch.mean((g_pred) ** 2)

        loss = loss_g + loss_f + loss_E

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
```

训练过程中，每隔一定步数将模型状态与损失记录保存：

* 每 100 步打印当前损失值与参数 $\lambda_1, \lambda_2$
* 每 20000 步保存一次中间模型
* 最后保存完整训练模型为 `PINN_final.pth`


#### 代码单元 6：模型保存
```python
torch.save(self.dnn.state_dict(), os.path.join(save_path, "PINN_final.pth"))
```

训练损失同时记录于 `train_loss.txt` 文件中，可用于绘制收敛曲线。

---

### 模型评估与预测

训练完成后，可加载模型并在任意 $(t, x, v)$ 点上进行分布函数与电场预测：

#### 代码单元 7：模型预测

```python
def predict(self, T_star, X_star, V_star):
    f, E = self.net_f(T_star, X_star, V_star)
    return f.detach().cpu().numpy(), E.detach().cpu().numpy()
```

模型预测输出将用于后续可视化分析与物理现象解释。



## 可视化与结果分析

模型训练完成后，我们选取固定的时间和空间点 $(t_0, x_0)$，对该点的速度方向上的分布函数 $f(t_0, x_0, v)$ 进行预测，并与真实值进行对比，以评估 PINN 对多维分布函数建模的精度。

下图展示了在 $t = 50$，$x = 5.0$ 时刻和位置上，速度范围 $v \in [-5, 5]$ 内的分布函数预测结果：

| ![](https://www.science42.tech/cases/caseMarkdown/VlasovEquation_Myh/viz/velocity_distribution.png) |
|:--:|
| **Fig.1** 在空间点 $(t=50, x=5)$ 上，速度分布函数的真实值与预测值对比图 |

#### 代码单元 8：结果可视化

```python
tru = f[80, 80, :]
pre = f_pred[80, 80, :]
v = np.linspace(-5, 5, 257)[v_range[0]:v_range[1]]
plt.plot(v, tru, label="truth")
plt.plot(v, pre, label="prediction")
plt.xlabel("Velocity")
plt.ylabel("Normalized Velocity Distribution Function")
plt.legend()
plt.savefig("../../markdown/VlasovEquation_Myh/viz/velocity_distribution.png", dpi=300)
```

从图中可以看出，PINN 模型成功拟合了真实分布函数的变化趋势，在峰值、形状和宽度等关键特征上表现良好，验证了该方法在高维动力学系统建模中的有效性。

> 🧠 **说明**：可视化结果表明，PINN 不仅能够在无监督条件下准确建模 Vlasov 动力学过程，还能有效捕捉微小速度扰动与电场耦合引起的非线性演化行为，展现出对复杂等离子体系统建模的高精度能力。



## 主函数与运行逻辑

项目主程序围绕 PINN 模型的训练与预测过程展开，主要包括以下关键步骤:


### 1. 数据加载与预处理

模型使用的是三维数据张量 $f(t, x, v)$ 和 $E(t, x, v)$，分别表示分布函数与电场。首先加载原始数据，并提取所需的时间、空间与速度子区间：


#### 代码单元 9：数据加载和预处理
```python

E = np.load("./data/E.npy")
f = np.load("./data/f.npy")

t = np.linspace(0, 62.5, E.shape[0])
x = np.linspace(0, 10, 257)
v = np.linspace(-5, 5, 257)

T, X, V = np.meshgrid(t, x, v)
X_star = np.hstack((T.flatten()[:, None], X.flatten()[:, None], V.flatten()[:, None]))
f_star = f.flatten()[:, None]

```

---

### 2. 构建训练集样本

从 $(t,x,v)$ 网格中随机采样 $N_u$ 个训练点，并提取对应的分布函数与电场值作为监督信号：

#### 代码单元 10：构造训练样本

```python
idx = np.random.choice(X_star.shape[0], N_u, replace=False)
X_u_train = X_star[idx, :]
E_train = E[idx_on_tx[0], idx_on_tx[1]]
f_train = f_star[idx, :]
```

---

### 3. 网络结构与训练配置

设置网络结构（输入为 3，输出为 2），采用 8 层宽度为 50 的隐藏层：

#### 代码单元 11：配置训练参数与网络结构

```python
layers = [3, 50, 50, 50, 50, 50, 50, 50, 50, 2]
model = PhysicsInformedNN(X_u_train, E_train, f_train, layers)
```

---

### 4. 模型训练与预测控制

训练与推理过程通过 `train` 变量切换控制：

#### 代码单元 12：训练模式与读取模式

```python
if train:
    model.train(step)
else:
    model.load_model("PINN_final.pth")
    f_pred, E_pred = model.predict(T_star, X_star, V_star)
```

* 当 `train = True` 时，训练网络并保存模型；
* 当 `train = False` 时，加载已有模型进行预测。

最终输出的 $f_{\text{pred}}$, $E_{\text{pred}}$ 将用于后续可视化与物理分析。

---


## 参数识别与物理解释

PINN 模型不仅拟合了分布函数 $f(t,x,v)$ 与电场 $E(t,x)$ 的动态演化过程，还通过训练自动识别控制方程中的两个关键物理参数：

- $\lambda_1$：粒子在空间方向上的自由传播系数，理论值为 $1.0$
- $\lambda_2$：电场加速度项的系数，对应归一化荷质比，理论值为 $-1.0$

这两个参数被定义为 `torch.nn.Parameter`，并作为神经网络的一部分，在反向传播过程中不断更新，从而实现端到端的物理反演：

#### 代码单元 13：参数识别

```python
self.lambda_1 = torch.nn.Parameter(torch.tensor([0.0], requires_grad=True).to(device))
self.lambda_2 = torch.nn.Parameter(torch.tensor([0.0], requires_grad=True).to(device))
```

训练过程中，参数值的演化情况会被实时打印：

```text
Epoch: 10000, Loss: 2.301e-03, Lambda_1: 0.997, Lambda_2: -0.981
```

最终拟合出的参数将与理论值进行对比，以验证模型的识别能力与物理一致性。

> 🔍 **提示：**
> - 若已知理论参数值（如 $\lambda_1 = 1.0$，$\lambda_2 = -1.0$），可在训练结束后进行误差对比，评估参数反演精度。
> - 可将 $\lambda_1, \lambda_2$ 的训练曲线与总损失曲线同步绘制，辅助分析收敛性与识别稳定性。

## 贡献与许可证

恭喜您完成本项目的全部 Tutorial 学习！您可以使用本文提供的模块化代码在您自己的 Notebook 中运行各个代码单元，并根据实际需求调整参数或代码结构。

**贡献者：**  
- Yuhao Ma 

<!-- 保留为空- 内容合格 添加 License Key -->
**许可证：**  
本项目代码遵循 [GNU 通用公共许可证 第三版（GPLv3）](https://www.gnu.org/licenses/gpl-3.0.html)。您可以自由使用、修改和分发该代码，但需保留原始版权声明，并在分发时提供相同的许可证。

版权 © 硒钼科技（北京）。更多信息请访问 [Science42](https://www.science42.tech/#/index)。







