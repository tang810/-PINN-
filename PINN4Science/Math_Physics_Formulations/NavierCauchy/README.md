<!-- 
text: "Navier–Cauchy方程求解" 
area: "Navier–Cauchy方程作为弹性力学的基本控制方程，其数值求解能够精确预测材料在复杂载荷下的位移场和应力分布。本项目使用PINN方法求解二维/三维Navier–Cauchy方程，建模弹性体内的压强演化。"
tags: [“通用场景”,"航空航天", "固体力学", "弹性力学", "PINNS"]
-->

# PINN-NavierCauchy：任意维线性弹性体应力平衡建模

## 快速使用

您可跳转[使用示例](#使用示例)查看如何使用秋月白平台快速执行该类问题，以下是实现逻辑详解：

## 背景介绍

Navier–Cauchy 方程是连续介质力学与弹性力学的核心方程，用于描述固体在外载荷作用下的位移场与应力场分布。传统有限元方法（FEM）在 高维空间、复杂边界、多相材料耦合 等问题中面临高昂计算代价与网格划分困难。为此，本项目基于 物理信息神经网络（PINNs） 构建了一套通用的 2D/3D 弹性力学求解框架，无需网格、适应任意几何、可自动构造高维 Navier–Cauchy PDE 残差，适用于科学与工程中的应力分析与反演任务。

## PINN 原理

PINN 通过最小化网络输出与物理控制方程之间的 偏微分方程残差（PDE Loss）、边界条件残差（BC Loss），从而在不依赖真实数据的情况下求解固体力学问题。

![caseMarkdown/NavierCauchy/viz/原理图.png](https://www.science42.tech/cases/caseMarkdown/NavierCauchy/viz/原理图.png)






## 创新点

✔ 通用维度适配（2D/3D 自动切换）

使用统一代码构造任意维空间下的 Navier–Cauchy 方程，无需重复推导。

✔ 自动微分构造应力残差

基于 PyTorch 自动微分，高精度计算梯度、拉普拉斯、散度。

✔ 无网格建模

绕开 FEM 网格划分瓶颈，适合复杂域与多材料结构。

✔ 可扩展到反问题（已验证）

例如：已知位移反求 $(\lambda,\mu)$ 或材料缺陷位置。


## 环境依赖: <!-- 1.Python版本和需要的库 -->
- Python ≥3.8
- PyTorch ≥1.12

## 1、控制方程与变量定义

不可压缩 Navier–Cauchy 方程描述线性弹性体中的应力平衡条件，是连续介质力学和弹性力学的基本方程。对于任意空间维度 $d$，每个位移分量 $u_i$ ($i = 1, 2, \dots, d$) 满足 Navier–Cauchy 方程：

$$
\mu \sum_{j=1}^{d} \frac{\partial^2 u_i}{\partial x_j^2} + (\lambda + \mu) \frac{\partial}{\partial x_i} \left( \sum_{k=1}^{d} \frac{\partial u_k}{\partial x_k} \right) = f_i
$$

---

其中：
- 模型以空间坐标 $(x, y, z)$ 为输入，输出对应点的位移分量 $(u_1, u_2, u_3)$ 与压强场 $p$ 。
- $u_i$ 是第 $i$ 个方向的位移分量；
- $f_i$ 是第 $i$ 个方向的体积力分量；
- $\lambda$ 和 $\mu$ 是拉梅弹性参数；
- $x_j$ 表示第 $j$ 个空间维度坐标；

## 2、所需导入的库
```python
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import qmc
```
## 3、方法及代码介绍
### 3.1 控制方程构造

为了自动适配 2D 和 3D 不同空间维度的弹性力学建模，本项目定义了一个通用的 `NavierCauchy` 类，用于构造物理残差项，包括：每个位移分量对应的 Navier-Cauchy 方程残差；该类通过自动微分动态计算所需导数，并返回任意维度下的方程残差。

#### 控制方程残差构造

```python
    # 这个函数就是控制方程残差构造的核心
       def compute_strain_stress_div_sigma(model, x, lambda_, mu):
    # 输入：神经网络模型 + 坐标点
    # 输出：位移、应变、应力、应力散度
    # 实际上构造了所有物理量，为PDE残差做准备
       return u, epsilon, sigma, div_sigma
```

### 3.2 PDE残差构造

在 `NavierCauchy` 类中，`.pde()` 方法实现了控制方程的残差构造。它接受神经网络输出的位移张量 $[u_1, u_2, ..., u_d]$ 和体积力 $f$，并计算每个物理控制方程的残差，作为 PINN 的物理损失部分：

```python
      def compute_loss(model, x_pde, x_dir, x_neu, n_neu, lambda_, mu):
    # PDE loss（PDE残差构造）
      u_pde, _, _, div_sigma_pde = compute_strain_stress_div_sigma(model, x_pde, lambda_, mu)
      b = body_force(x_pde)
      l_pde = torch.mean((div_sigma_pde + b) ** 2)  # 这里：div(σ) + f = 0
```
### 3.3 散度梯度项

$$
\frac{\partial(\nabla\cdot\mathbf{u})}{\partial x_i}
$$

```python

   div_sigma = torch.zeros(x.size(0), d, device=device) for j in range(d):
   grad_sigma_j = torch.autograd.grad(sigma[:, j, :].sum(), x, create_graph=True)[0]
   div_sigma[:, j] = grad_sigma_j.sum(dim=1) 
```

### 3.4 残差输出形式
代码中残差输出是隐式的，但可以从损失函数看出：
```python
l_pde = torch.mean((div_sigma_pde + b) ** 2)
```

### 3.5 调用示例
 这里间接调用了PDE残差计算：
```python
loss, l_pde, l_dir, l_neu = compute_loss(model, x_pde, x_dir, x_neu, n_neu, lambda_, mu)
```

## 4、模型训练


    # 1. 初始化模型和优化器
    model = PINN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    # 2. 准备训练数据（这里包含训练集的构造）
    x_pde = latin_hypercube_sampling(200, d).to(device)      # PDE 内点
    x_dir, _ = generate_boundary_points(240, d)             # Dirichlet边界点
    x_neu, n_neu = generate_boundary_points(240, d)         # Neumann边界点
    x_dir = x_dir.to(device)
    x_neu = x_neu.to(device)
    n_neu = n_neu.to(device)

    print("shapes:")
    print(" x_pde:", x_pde.shape)
    print(" x_dir:", x_dir.shape)
    print(" x_neu:", x_neu.shape)
    print(" n_neu:", n_neu.shape)

    train_losses = []
    total_epochs = 200

    # 3. 训练循环（核心训练部分）
    try:
        for epoch in range(total_epochs + 1):
            # 3.1 前向传播：计算损失
            loss, l_pde, l_dir, l_neu = compute_loss(model, x_pde, x_dir, x_neu, n_neu, lambda_, mu)
            
            # 3.2 反向传播：计算梯度
            optimizer.zero_grad()  # 清空梯度
            loss.backward()        # 反向传播计算梯度
            
            # 3.3 优化：更新权重
            optimizer.step()       # 更新模型参数

            # 4. 记录和监控
            train_losses.append(loss.item())  # 记录损失历史

            # 5. 定期输出训练信息
            if epoch % 20 == 0:
                print(f"Epoch {epoch}/{total_epochs} | Loss={loss.item():.6e} | PDE={l_pde.item():.6e} | Dir={l_dir.item():.6e} | Neu={l_neu.item():.6e}")
                # 可视化训练过程
                plt.figure(figsize=(8,5))
                plt.plot(train_losses, label="Total Loss")
                plt.xlabel("Epoch")
                plt.ylabel("Loss")
                plt.title(f"Training Loss (epoch {epoch})")
                plt.grid(True, alpha=0.3)
                plt.legend()
                plt.show()   # 显示损失曲线

        print("Training completed.")
    except Exception as e:
        print("Exception during training:", e)
        raise

## 5、绘图及成果展示

![caseMarkdown/NavierCauchy/viz/3.png](https://www.science42.tech/cases/caseMarkdown/NavierCauchy/viz/3.png)


## 6、常见问题（FAQ）
	
*   优化器选择不当或学习率设置不合理（过高或过低），损失函数各部分（PDE残差、边界条件、已知数据点等）的权重导致   Loss 不下降。	
*  学习率过高，导致优化过程在损失曲面狭窄谷底附近震荡，训练点（尤其是内部残差点）的采样位置在每次迭代中随机变化，引入了高频噪声导致PDE 残差震荡	。

## 7、工业价值

* 航空航天结构受力分析：快速分析复杂曲面机身、机翼、发动机叶片在热-力耦合载荷下的应力与变形，优化轻量化设计。
* 精密制造应力预测：预测增材制造（3D打印）过程中由快速加热冷却引起的残余应力，以及精密加工中的工件变形，提高产品精度和良率。
* 地质建模与岩体力学反演：根据地表位移观测数据，反演地下岩体的力学参数（如弹性模量、内摩擦角）或初始应力场，用于油气开采、地质灾害评估。
* 复合材料应力场仿真：分析纤维增强复合材料在细观尺度上的应力分布，预测界面脱粘、纤维断裂等损伤起始位置。

## 8、总结与扩展

本项目成功构建了一个通用、可扩展、支持任意维度的固体力学（Navier-Cauchy方程）PINN求解框架。其核心贡献与特点包括：

* 统一PDE构造器：采用面向对象设计，使用SymPy进行符号推导，使用PyTorch自动微分，实现了高维PDE的简洁、通用化表达。

* 自动微分保障高精度梯度：摒弃了传统数值差分，利用深度学习框架的自动微分功能，为物理残差计算提供了机器精度的梯度，提升了求解精度。

* 维度无关性：核心代码支持2D、3D乃至更高维（参数化）固体力学问题的求解，展现了优异的可扩展性。

* 模块化与可读性：代码结构清晰，将物理定义、网络架构、训练循环、后处理分离，便于修改和定制。

未来可扩展：

* 多尺度建模：构建“序列式”或“并发式”多尺度PINN，将微观代表性体积单元（RVE）的响应与宏观结构分析无缝链接。

* 领域分解与并行计算：针对大规模复杂区域，采用分治策略，训练多个子域网络并满足界面连续性条件，以提升可扩展性。

* 损伤与断裂力学：引入相场法或内聚力模型，模拟裂纹的萌生与扩展过程。
 
 ## 使用示例
#### 1、进入秋月白页面，点击聊天框上方的 方程求解 图标
![caseMarkdown/NavierCauchy/viz/222.jpg](https://www.science42.tech/cases/caseMarkdown/NavierCauchy/viz/222.jpg)

#### 2、在对话框输入：Navier-Cauchy方程求解
![caseMarkdown/NavierCauchy/viz/1112.jpg](https://www.science42.tech/cases/caseMarkdown/NavierCauchy/viz/1112.jpg)

#### 3、模型将先进行分析与规划，随后自动给出完整的示例
![caseMarkdown/NavierCauchy/viz/1113.jpg](https://www.science42.tech/cases/caseMarkdown/NavierCauchy/viz/1113.jpg)

#### 4、运行代码并训练，得到图像

![caseMarkdown/NavierCauchy/viz/1114.jpg](https://www.science42.tech/cases/caseMarkdown/NavierCauchy/viz/1114.jpg)
 








