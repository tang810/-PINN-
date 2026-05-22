<!-- text: "3D 线性弹性力学：翼型结构力-位移混合约束的物理信息神经网络（PINN）求解", area: "本项目专注于利用**物理信息神经网络（PINN）**高效解决**翼型结构**在复杂载荷下的三维线性弹性力学问题。特别是，通过施加精确的**位移边界约束**和**力边界约束**，实现对翼型变形的精确预测。传统数值方法在处理复杂几何和边界条件时面临网格划分的挑战，而PINN通过将控制方程、位移边界条件和力边界条件直接编码到神经网络的损失函数中，提供了一种无网格的解决方案。项目目标是精确预测三维翼型在给定载荷下的位移场 $(u_x, u_y, u_z)$。", tags: [ "3D 弹性力学", "PINN",  "翼型结构", "位移约束", "力约束" ] -->

# 3D 线性弹性力学：翼型结构力-位移混合约束的物理信息神经网络求解

## 项目概述

本项目旨在利用**物理信息神经网络 (Physics-Informed Neural Network, PINN)** 解决**三维 (3D) 线性弹性力学问题**，特别聚焦于**翼型结构**在**位移边界约束**和**力边界约束**下的变形分析。翼型结构在航空航天、风力发电等领域具有关键应用，其在复杂载荷下的位移响应、应力分布对于结构完整性、气动性能和振动特性至关重要。传统的数值方法（如有限元法）在处理复杂几何、多尺度问题或需要高精度梯度信息时，可能面临精细网格划分的巨大挑战和计算资源的限制。

PINN 作为一种新兴的求解偏微分方程（PDEs）的方法，通过将物理定律（控制方程）和初始/边界条件直接嵌入到神经网络的损失函数中，实现了无网格的端到端求解。它能够同时学习物理系统的状态（如位移场）和满足其所遵循的物理定律。

本项目专注于求解稳态三维弹性力学问题，通过训练一个深度神经网络，使其能够精确预测三维**翼型结构**在给定坐标 $(x, y, z)$ 处的位移场 $(u_x, u_y, u_z)$。本项目的核心特点包括：

*   直接在连续域上求解弹性力学方程，无需显式网格划分，尤其适用于复杂**翼型几何**。
*   利用自动微分精确计算位移场的梯度，进而得到应变、应力及表面**牵引力**。
*   通过最小化结合物理方程残差、**位移边界条件**误差和**力边界条件**误差的复合损失函数进行训练。
*   **若数据文件不存在，可自动生成简化的 3D NACA 翼型几何数据**，并派生出必要的边界条件。

|                   ![img](./viz/1.png)                    |
| :------------------------------------------------------: |
| **Fig. 1** 3D 弹性力学 PINN 预测的**翼型结构**位移场示例 |

该图展示了 PINN 模型对三维**翼型结构**预测的位移场 $u, v, w$ 及其大小。

## 核心功能与方法

*   **三维弹性力学求解:** 针对各向同性线性弹性材料，求解**翼型结构**在给定**体力（模拟外部载荷）**作用、**位移边界约束**和**力边界约束**下的平衡方程。
*   **物理信息神经网络 (PINN):** 将 3D 弹性力学 Navier-Cauchy 方程、**位移边界条件**和**力边界条件**直接编码到神经网络的损失函数中。
*   **全连接神经网络 (FCN):** 采用 10 层、每层 50 个神经元的全连接网络作为函数逼近器，从输入坐标 $(x, y, z)$ 预测位移 $(u, v, w)$。
*   **自动微分 (Automatic Differentiation):** 利用 PyTorch 的自动微分功能，精确计算位移场对空间坐标的各阶导数（用于构建应变、应力、**牵引力**和 PDE 残差）。
*   **复合损失函数:** 包含 PDE 残差损失、**位移边界条件**损失和**力边界条件**损失，驱动网络学习满足物理定律和边界约束的解。
*   **多阶段学习率调度:** 在训练过程中采用阶梯式学习率衰减策略（如 0.001 -> 0.0002 -> 0.00004），以提高模型的收敛性和精度。
*   **三维可视化:** 提供直观的三维散点图，展示预测的**翼型位移场**、总位移大小和 von Mises 应力分布，以及训练损失历史。

## 数学背景

本项目解决的是在三维域 $\Omega$ 内定义的**翼型结构**的**线性弹性力学问题**。该问题通过物理信息神经网络（PINN）实现求解，着重于在**位移边界约束**和**力边界约束**下的精确位移场预测。

### 物理约束

1.  **材料本构参数 (Material Constitutive Parameters)**
    对于各向同性线弹性材料，其力学行为由杨氏模量 $E$ 和泊松比 $\nu$ 决定。在弹性力学控制方程中，通常使用拉梅常数 $\lambda$ 和剪切模量 $G$（或 $\mu$），它们与 $E$ 和 $\nu$ 的关系如下：

    $$
    G = \frac{E}{2(1+\nu)} 
    $$
    
    $$
    \lambda = \frac{E\nu}{(1+\nu)(1-2\nu)} 
    $$
    
    在代码中，严格遵循“代码一”的默认值，设置为 $E = 100$ 和 $\nu = 0.3$。

2.  **小应变理论 (Small Strain Theory)**
    位移场 $(u, v, w)$ 在笛卡尔坐标系下的应变张量分量（工程应变）定义为：
    
    $$
    \varepsilon_{xx} = \frac{\partial u}{\partial x}, \quad \varepsilon_{yy} = \frac{\partial v}{\partial y}, \quad \varepsilon_{zz} = \frac{\partial w}{\partial z} 
    $$
    
    $$
    \gamma_{xy} = \frac{\partial u}{\partial y} + \frac{\partial v}{\partial x}, \quad \gamma_{yz} = \frac{\partial v}{\partial z} + \frac{\partial w}{\partial y}, \quad \gamma_{xz} = \frac{\partial u}{\partial z} + \frac{\partial w}{\partial x} 
    $$

3.  **线性本构关系 (Linear Constitutive Relation / Hooke's Law)**
    对于各向同性线弹性材料，应力张量分量与应变张量分量通过广义胡克定律关联。以正应力 $\sigma_{xx}$ 和剪应力 $\tau_{xy}$ 为例：
    
    $$
    \sigma_{xx} = \lambda(\varepsilon_{xx} + \varepsilon_{yy} + \varepsilon_{zz}) + 2G\varepsilon_{xx} 
    $$
    
    $$
    \tau_{xy} = G\gamma_{xy}
    $$
    
    （其他应力分量 $\sigma_{yy}, \sigma_{zz}, \tau_{yz}, \tau_{xz}$ 具有类似形式）

4.  **平衡方程 (Equilibrium Equations)**
    在存在体力 $f_x, f_y, f_z$ 的情况下，翼型结构在静力平衡时需要满足的平衡方程（或将其代入应变-位移和应力-应变关系后得到的**Navier-Cauchy 方程**）：
    **x 方向:**
    
    $$
    (2G+\lambda) \frac{\partial^2 u}{\partial x^2} + G \left( \frac{\partial^2 u}{\partial y^2} + \frac{\partial^2 u}{\partial z^2} \right) + (G+\lambda) \left( \frac{\partial^2 v}{\partial x \partial y} + \frac{\partial^2 w}{\partial x \partial z} \right) + f_x = 0 
    $$
    
    **y 方向:**
    
    $$
    (2G+\lambda) \frac{\partial^2 v}{\partial y^2} + G \left( \frac{\partial^2 v}{\partial x^2} + \frac{\partial^2 v}{\partial z^2} \right) + (G+\lambda) \left( \frac{\partial^2 u}{\partial y \partial x} + \frac{\partial^2 w}{\partial y \partial z} \right) + f_y = 0 
    $$
    
    **z 方向:**
    
    $$
    (2G+\lambda) \frac{\partial^2 w}{\partial z^2} + G \left( \frac{\partial^2 w}{\partial x^2} + \frac{\partial^2 w}{\partial y^2} \right) + (G+\lambda) \left( \frac{\partial^2 u}{\partial z \partial x} + \frac{\partial^2 v}{\partial z \partial y} \right) + f_z = 0 
    $$
    
    在代码中，体力分量 $f_x, f_y, f_z$ 严格遵循“代码一”的默认值，设置为 $0.1$。

5.  **位移边界条件 (Displacement Boundary Conditions)**
    在**翼型结构**的位移边界 $\partial\Omega_{BC\_disp}$ 上，施加 Dirichlet 位移边界条件，即直接给定位移值：
    
    $$
    u(x_b, y_b, z_b) = u_{\text{target}}(x_b, y_b, z_b)
    $$
    
    $$
    v(x_b, y_b, z_b) = v_{\text{target}}(x_b, y_b, z_b) 
    $$
    
    $$
    w(x_b, y_b, z_b) = w_{\text{target}}(x_b, y_b, z_b)
    $$
    这些目标位移值从预处理的 `.mat` 数据文件中加载（若文件不存在则自动生成），模拟了翼型在特定区域（如翼根）的固定或受限情况。

6.  **力边界条件 (Force Boundary Conditions)**
    在**翼型结构**的力边界 $\partial\Omega_{BC\_force}$ 上，施加 Neumann 力边界条件，即给定位移边界点处的表面**牵引力**。根据柯西应力定理，表面**牵引力** $t$ 与内部应力张量 $\boldsymbol{\sigma}$ 和边界法向量 $\boldsymbol{n}$ 的关系为 $t_i = \sigma_{ij} n_j$。
    
    $$
    t_x = \sigma_{xx} n_x + \sigma_{xy} n_y + \sigma_{xz} n_z = t_{x, \text{target}}
    $$
    
    $$
    t_y = \sigma_{xy} n_x + \sigma_{yy} n_y + \sigma_{yz} n_z = t_{y, \text{target}}
    $$
    
    $$
    t_z = \sigma_{xz} n_x + \sigma_{yz} n_y + \sigma_{zz} n_z = t_{z, \text{target}}
    $$
    代码中模拟了沿 Z 轴的均匀压力载荷，并假设法向量为 $(0,0,1)$。

#### 物理方程参数说明

| 参数                      | 含义                                  | 默认值 |
| :------------------------ | :------------------------------------ | :----- |
| $E$                       | 杨氏模量 (Young's modulus)            | `100`  |
| $\nu$                     | 泊森比 (Poisson's ratio)              | `0.3`  |
| $G$                       | 剪切模量 (Shear modulus)              | —      |
| $\lambda$                 | 拉梅常数 (Lamé constant)              | —      |
| $u, v, w$                 | 位移分量在 **x, y, z** 方向           | —      |
| $\varepsilon_{xx}, \dots$ | 正应变分量 (e.g., $\varepsilon_{xx}$) | —      |
| $\gamma_{xy}, \dots$      | 剪应变分量 (e.g., $\gamma_{xy}$)      | —      |
| $\sigma_{xx}, \dots$      | 正应力分量 (e.g., $\sigma_{xx}$)      | —      |
| $\tau_{xy}, \dots$        | 剪应力分量 (e.g., $\tau_{xy}$)        | —      |
| $f_x, f_y, f_z$           | 体力分量                              | `0.1`  |
| $t_x, t_y, t_z$           | 表面**牵引力**分量                    | —      |
| $n_x, n_y, n_z$           | 表面法向量分量                        | —      |

### PINN 损失函数

为了将物理约束嵌入到神经网络训练中，我们主要在损失函数中引入了平衡方程（Navier-Cauchy 方程）残差、位移边界条件残差和力边界条件残差。

#### PDE 残差损失 ($L_E$)

该损失项衡量神经网络预测的位移场在内部域搭配点上对 Navier-Cauchy 平衡方程的满足程度。
$$
L_E = \frac{1}{N_{\rm col}} \sum_{(x_c, y_c, z_c) \in \Omega_{\rm col}} \left( \left(\text{Eq1}\right)^2 + \left(\text{Eq2}\right)^2 + \left(\text{Eq3}\right)^2 \right) 
$$
其中，$\text{Eq1}, \text{Eq2}, \text{Eq3}$ 分别代表上述平衡方程在 $x, y, z$ 方向的左侧项。

#### 位移边界条件损失 ($L_{BC}$)

该损失项衡量神经网络预测的位移场在**翼型结构**的位移边界 $\partial\Omega_{BC\_disp}$ 上的值与给定目标位移之间的偏差。
$$
L_{BC} = \frac{1}{N_{BC\_disp}} \sum_{(x_b, y_b, z_b) \in \partial\Omega_{BC\_disp}} \left( (u_{NN}-u_{\text{target}})^2 + (v_{NN}-v_{\text{target}})^2 + (w_{NN}-w_{\text{target}})^2 \right) 
$$

#### 力边界条件损失 ($L_{Force}$)

该损失项衡量神经网络预测的**牵引力**在**翼型结构**的力边界 $\partial\Omega_{BC\_force}$ 上的值与给定目标**牵引力**之间的偏差。
$$
L_{Force} = \frac{1}{N_{BC\_force}} \sum_{(x_f, y_f, z_f) \in \partial\Omega_{BC\_force}} \left( (t_{x,NN}-t_{x,\text{target}})^2 + (t_{y,NN}-t_{y,\text{target}})^2 + (t_{z,NN}-t_{z,\text{target}})^2 \right) 
$$

#### 总损失函数 ($\mathcal{L}$)

总损失函数是各项子损失的加权和：

$$
\mathcal{L} = \alpha_E L_E + \alpha_{BC} L_{BC} + \alpha_{Force} L_{Force}
$$
其中 $\alpha_E$, $\alpha_{BC}$ 和 $\alpha_{Force}$ 是可调节的权重系数，严格遵循“代码一”的默认值，设置为 `lam_equ = 1`，`lam_bcs = 1` 和 `lam_force = 1`。通过最小化此总损失，神经网络被驱动学习满足所有物理约束的**翼型**位移场。

## 环境与依赖

-   Python ≥ 3.8
-   PyTorch ≥ 1.10 (代码中默认使用 `torch.float32`)
-   NumPy
-   Matplotlib (用于数据可视化)
-   SciPy (用于加载 `.mat` 数据文件，包括 `scipy.stats.qmc` 用于拉丁超立方抽样)
-   `typing`, `collections`, `math`, `os` (标准库)

## 快速开始

### 数据文件

本项目在 `./data/` 目录下需要一个名为 `airfoil_data.mat` 的 MATLAB 格式数据文件。若此文件不存在，代码将**自动生成一个简化的 3D NACA 翼型几何数据**并保存为 `sample_airfoil.mat`，然后使用该文件来派生翼型结构的边界条件点（位移边界点和力边界点）和域内方程搭配点。

### 安装依赖

建议使用虚拟环境进行安装：

```bash
conda create -n pinn_3d_elasticity_airfoil python=3.9
conda activate pinn_3d_elasticity_airfoil
pip install torch torchvision torchaudio --extra-index-url https://download.pytorch.org/whl/cu118 # 根据你的CUDA版本选择
pip install numpy matplotlib scipy
```

### 运行脚本

本项目的所有代码集中在一个文件 `main.py` (此处为了演示，我们假设你将提供的代码保存为 `main.py`)。

**训练与评估 (一体化运行)**

直接运行 `main.py` 将执行完整的训练和评估流程。默认会进行 1 次独立的训练 (`for loop in range(0, 1)`)，训练过程包含三个学习率衰减阶段，总计 5000 个 Epoch。

```bash
python main.py
```

**关键默认参数 (在 `train_airfoil_model` 函数中设置):**

*   `E = 100` (杨氏模量，严格遵循代码一)
*   `nu = 0.3` (泊松比，严格遵循代码一)
*   `N_neu = 50` (神经网络隐藏层神经元数量，严格遵循代码一)
*   `N_HLayer = 10` (神经网络隐藏层数量，严格遵循代码一)
*   `N_f_eq_points = 20000` (PDE 方程搭配点数量，严格遵循代码一)
*   `lam_bcs = 1` (位移边界条件损失权重，严格遵循代码一)
*   `lam_equ = 1` (方程损失权重，严格遵循代码一)
*   `lam_force = 1` (力边界条件损失权重，与代码一中的其他损失权重保持一致)
*   总训练 Epoch 数: 2000 + 2000 + 1000 = 5000 Epoch
*   初始学习率 `lr = 0.001` (严格遵循代码一，并在此基础上进行阶梯衰减)

训练过程中会周期性打印损失信息。训练完成后，模型将保存到 `./models/` 目录，并生成一个名为 `airfoil_pinn_results.png` 的 3D 可视化图表，展示**翼型结构**的位移场、应力分布及训练历史。

**单独测试已训练模型**

如果你已经有训练好的模型权重 (`.pth` 文件)，可以修改 `main()` 函数中 `mode` 变量为 `"test"`，并修改 `model_path` 指向你的模型路径，然后运行：

```bash
python main.py
```

这将加载指定模型，并对评估数据进行**翼型位移场**预测和可视化。

## 模型构建

#### 代码单元 1：全连接神经网络模型 (FCNet)

这个代码块定义了 `FCNet` 类，它是一个**全连接神经网络 (Fully Connected Network, FCN)**，作为 PINN 的基础函数逼近器。它用于从输入的三维坐标 $(x, y, z)$ 预测**翼型结构**的位移场 $(u, v, w)$。

```python
class FCNet(torch.nn.Module):
    def __init__(self, num_ins=3,
                 num_outs=3,
                 num_layers=10, # 隐藏层数量，严格保持和代码一一致
                 hidden_size=50, # 每层神经元数量，严格保持和代码一一致
                 activation=torch.nn.Tanh):
        super(FCNet, self).__init__()

        # 构建神经网络的层结构，包括输入层、多个隐藏层和输出层
        layers = [num_ins] + [hidden_size] * num_layers + [num_outs]
        self.depth = len(layers) - 1 # 网络的深度 (层数)

        self.activation = activation # 使用 Tanh 激活函数

        layer_list = list()
        # 逐层构建线性层和激活函数
        for i in range(self.depth - 1):
            layer_list.append(
                ('layer_%d' % i, torch.nn.Linear(layers[i], layers[i + 1]))
            )
            layer_list.append(('activation_%d' % i, self.activation()))

        # 构建最后一层（输出层），没有激活函数
        layer_list.append(
            ('layer_%d' % (self.depth - 1), torch.nn.Linear(layers[-2], layers[-1]))
        )
        # 将所有层组合成一个有序字典，再转换为 Sequential 模型
        layerDict = OrderedDict(layer_list)
        self.layers = torch.nn.Sequential(layerDict)

    def forward(self, x):
        # 前向传播，将输入 x 依次通过所有定义的层
        out = self.layers(x)
        return out
```

> 💡 **解读：**
>
> -   **功能**：实现一个可配置层数和每层神经元数量的全连接神经网络。
> -   **核心**：使用 `torch.nn.Linear` 定义线性变换层，`torch.nn.Tanh` 定义激活函数。`OrderedDict` 和 `torch.nn.Sequential` 使得网络结构清晰且易于构建。
> -   **用途**：作为 PINN 的核心近似器，接收三维坐标 `(x,y,z)` 作为输入，输出对应的**翼型**位移 `(u,v,w)`。

#### 代码单元 2：物理信息神经网络 (AirfoilStructuralPINN) 框架

这个代码块定义了 `AirfoilStructuralPINN` 类，它是整个 PINN 求解器的核心。它封装了神经网络模型、材料参数、损失函数计算逻辑、优化器和训练流程。

```python
class AirfoilStructuralPINN:
    def __init__(self, E=100, nu=0.3, layers=10, hidden_size=50, learning_rate=0.001, # 严格保持和代码一一致
                 bc_weight=1, eq_weight=1, force_weight=1, net_params=None): # 严格保持和代码一一致

        self.E = E
        self.nu = nu
        self.hidden_size = hidden_size

        # 损失权重
        self.alpha_b = bc_weight # 位移边界条件权重
        self.alpha_e = eq_weight # 方程权重
        self.alpha_force = force_weight # 力边界条件权重
        # 初始化损失值，用于打印
        self.loss_b = 0.0
        self.loss_e = 0.0
        self.loss_force = 0.0
        # 损失跟踪器
        self.loss_bcs_all = []
        self.loss_equ_all = []
        self.loss_sum_all = []

        # 初始化神经网络 (FCNet)
        self.net = FCNet(
            num_ins=3, num_outs=3, num_layers=layers, hidden_size=self.hidden_size
        ).to(device)

        # 如果提供了预训练模型参数，则加载
        if net_params and os.path.exists(net_params):
            load_params = torch.load(net_params, map_location=device)
            self.net.load_state_dict(load_params['model_state_dict'])
            print(f"加载预训练模型: {net_params}")

        # 初始化优化器 (Adam)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=learning_rate, weight_decay=0) # 严格保持和代码一一致

        print(f"翼型PINN模型初始化: E={self.E:.1f}, ν={self.nu:.2f}, 网络{layers}×{hidden_size}")

    # ... (其他方法，如 set_boundary_data, set_force_boundary_data, set_eq_training_data, neural_net_u 等)
```

> 💡 **解读：**
>
> -   **功能**：构建 PINN 求解器的骨架，包括神经网络模型、物理参数、损失权重和优化器。
> -   **核心**：
>     -   `initialize_NN` 负责创建 `FCNet` 实例。
>     -   `neural_net_u` 执行神经网络的前向传播，将 3D 坐标映射到 3D 位移。
>     -   初始化时可以加载预训练模型，并配置 Adam 优化器。
>     -   关键参数 `E`, `nu`, `layers`, `hidden_size`, `learning_rate`, `bc_weight`, `eq_weight`, `force_weight` 都严格遵循“代码一”的数值设置。
> -   **用途**：作为整个 PINN 训练和预测过程的统一接口，用于求解**翼型结构**的弹性问题。

#### 代码单元 3：数据加载与预处理 (AirfoilDataLoader)

这个代码块定义了 `AirfoilDataLoader` 类，负责从 MATLAB `.mat` 文件中加载所有必要的训练和评估数据，包括**翼型结构的位移边界条件点**、**力边界条件点**和 PDE 搭配点，并具有**数据自动生成**功能。

```python
class AirfoilDataLoader:
    def __init__(self, path='./data/'):
        self.path = path
        os.makedirs(self.path, exist_ok=True) # 确保数据目录存在

    def loading_boundary_data(self, filename: str):
        # 优先加载指定文件，若不存在则自动生成示例翼型数据
        filepath = os.path.join(self.path, filename)
        if not os.path.exists(filepath):
            print(f"数据文件不存在: {filepath}")
            print("创建示例翼型数据...")
            self.create_sample_airfoil_data(filename='sample_airfoil.mat')
            filename = 'sample_airfoil.mat' # 切换到示例文件名
            filepath = os.path.join(self.path, filename)

        # 加载位移边界条件数据和力边界条件数据
        try:
            data = scipy.io.loadmat(filepath)
            # ... (提取 x,y,z 坐标的逻辑)
            return self.generate_airfoil_boundary_conditions(x_coords, y_coords, z_coords) # 生成位移BC和力BC
        except Exception as e: # ... (错误处理)

    def loading_training_data(self, filename: str, n_points: int = 20000): # 严格保持和代码一一致
        # 加载或生成 PDE 方程训练点 (搭配点)
        filepath = os.path.join(self.path, filename)
        try:
            data = scipy.io.loadmat(filepath)
            # ... (如果文件有 x_domain, y_domain, z_domain 则加载，否则自动生成)
            return x_train_f, y_train_f, z_train_f
        except Exception as e: # ... (错误处理)

    def loading_evaluate_data(self, filename: str):
        # 加载评估点数据
        filepath = os.path.join(self.path, filename)
        try:
            data = scipy.io.loadmat(filepath)
            # ... (提取 x,y,z 坐标的逻辑)
            return x_coords, y_coords, z_coords
        except Exception as e: # ... (错误处理)

    def generate_airfoil_boundary_conditions(self, x_coords: np.ndarray, y_coords: np.ndarray, z_coords: np.ndarray):
        # 生成位移边界条件 (固定翼根)
        # ... (固定翼根点的选取逻辑)
        bc_data = (x_bc, y_bc, z_bc, u_bc, v_bc, w_bc)

        # 生成力边界条件 (翼面上受力)
        # ... (选取力作用点并施加模拟气动载荷的逻辑)
        force_bc_data = (x_force, y_force, z_force, fx_target, fy_target, fz_target, normal_x, normal_y, normal_z)
        return bc_data, force_bc_data

    def create_sample_airfoil_data(self, filename='sample_airfoil.mat'):
        # 生成简化的 NACA 0012 翼型 3D 点数据
        # ... (NACA 翼型几何生成和保存逻辑)
```

> 💡 **解读：**
>
> -   **功能**：封装了从外部 `.mat` 文件加载**翼型结构**所需数据的逻辑，并具备在文件不存在时**自动生成示例数据**的能力。
> -   **核心**：
>     -   `loading_boundary_data` 加载**位移边界条件**（固定翼根）和**力边界条件**（模拟气动载荷）的数据。
>     -   `loading_training_data` 加载 PDE 方程搭配点。
>     -   `loading_evaluate_data` 加载用于评估模型精度的翼型几何点。
>     -   `create_sample_airfoil_data` 实现了**NACA 翼型几何的程序化生成**，保证了即使没有现成数据也能运行。
> -   **用途**：为 PINN 训练提供所有必需的输入数据和验证数据。

#### 代码单元 4：弹性力学 PDE 残差计算

这个代码块展示了 `AirfoilStructuralPINN` 类中用于计算**Navier-Cauchy 方程 PDE 残差**的方法 `neural_net_equations`。它利用自动微分计算预测位移场的各阶导数，并构建物理方程的残差项，这些方程描述了**翼型结构**在受力下的平衡状态。

```python
class AirfoilStructuralPINN: # ... (部分代码省略，仅展示相关方法)
    # ...
    @staticmethod
    def autograd(y: torch.Tensor, x_list: List[torch.Tensor]) -> List[torch.Tensor]:
        # TorchScript 兼容的自动微分函数
        # ... (自动微分的实现逻辑)

    def neural_net_equation(self, x, y, z):
        # 通过神经网络预测位移 (u,v,w)
        u, v, w = self.neural_net_u(x, y, z)

        # 计算位移分量的一阶和二阶导数
        u_x, u_y, u_z = self.autograd(u, [x, y, z])
        # ... (计算 u_xx, u_yy, u_zz, u_xy, u_xz 等导数)
        # ... (计算 v 和 w 的类似导数)

        # 计算拉梅常数 G 和 lambda (la)
        G = self.E / (2 * (1 + self.nu))
        la = (self.E * self.nu) / ((1 + self.nu) * (1 - 2 * self.nu))

        # 定义体力分量，模拟翼型所受的均布载荷
        f_1 = 0.1 # 严格保持和代码一一致
        f_2 = 0.1 # 严格保持和代码一一致
        f_3 = 0.1 # 严格保持和代码一一致

        # 构建 Navier-Cauchy 方程的残差项
        eq1 = ((2 * G + la) * ( u_xx ) + G * (u_yy + u_zz) + ( G + la )*(v_xy + w_xz) + f_1)
        eq2 = ((2 * G + la) * ( v_yy ) + G * (v_xx + v_zz) + ( G + la )*(u_xy + w_yz) + f_2)
        eq3 = ((2 * G + la) * ( w_zz ) + G * (w_xx + w_yy) + ( G + la )*(u_xz + v_yz) + f_3)

        return eq1, eq2, eq3

    def neural_net_s(self, x, y, z):
        # 计算给定坐标处的应力分量 (sigma_xx, sigma_yy, sigma_zz, sigma_xy, sigma_yz, sigma_xz)
        # ... (根据位移导数和材料参数计算应力)

    def compute_traction_force(self, x, y, z, normal_x, normal_y, normal_z):
        # 计算表面牵引力 t_x, t_y, t_z
        # ... (根据应力分量和法向量计算牵引力)
```

> 💡 **解读：**
>
> -   **功能**：计算 3D 线性弹性力学 Navier-Cauchy 方程的残差，以及**应力**和**表面牵引力**。
> -   **核心**：
>     -   `autograd` 函数用于高效计算高阶导数。
>     -   Navier-Cauchy 方程的构建涉及位移的二阶导数，体力项 `f_1, f_2, f_3` 严格遵循“代码一”的默认值 0.1。
>     -   `neural_net_s` 基于应变和本构关系计算应力。
>     -   `compute_traction_force` 基于应力和表面法向量计算表面**牵引力**。
> -   **用途**：这些方法是构建 PINN 损失函数中 PDE 残差项和**力边界条件**损失项的基础。

#### 代码单元 5：损失函数前向计算

这个代码块展示了 `AirfoilStructuralPINN` 类中用于计算**总损失函数**的方法 `fwd_computing_loss_3d`。它结合了**翼型结构**的**位移边界损失**、PDE 残差损失和**力边界条件损失**。

```python
class AirfoilStructuralPINN: # ... (部分代码省略，仅展示相关方法)
    # ...
    def fwd_computing_loss_3d(self, loss_mode='MSE'):
        total_loss = 0.0

        # 1. 位移边界条件损失 (Dirichlet BCs)
        if hasattr(self, 'x_bc'):
            u_pred, v_pred, w_pred = self.neural_net_u(self.x_bc, self.y_bc, self.z_bc)
            # ... (计算 loss_b 的均方误差)
            total_loss += self.alpha_b * self.loss_b

        # 2. 平衡方程损失 (PDE Residual)
        if hasattr(self, 'x_f'):
            eq1_pred, eq2_pred, eq3_pred = self.neural_net_equation(self.x_f, self.y_f, self.z_f)
            # ... (计算 loss_e 的均方误差)
            total_loss += self.alpha_e * self.loss_e

        # 3. 力边界条件损失 (Neumann BCs)
        if hasattr(self, 'x_force'):
            t_x_pred, t_y_pred, t_z_pred = self.compute_traction_force(
                self.x_force, self.y_force, self.z_force,
                self.normal_x, self.normal_y, self.normal_z
            )
            # ... (计算 loss_force 的均方误差)
            total_loss += self.alpha_force * self.loss_force # 使用 lam_force = 1

        return total_loss, [self.loss_e, self.loss_b, self.loss_force if hasattr(self, 'loss_force') else 0.0]
```

> 💡 **解读：**
>
> -   **功能**：根据当前神经网络的预测和物理定律/**位移边界条件**/**力边界条件**，计算一个综合的损失值。
> -   **核心**：
>     -   调用 `neural_net_u` 计算**翼型边界**上的位移预测，并与目标值计算误差（`loss_b`）。
>     -   调用 `neural_net_equation` 计算 PDE 残差，并对其平方求均值（`loss_e`）。
>     -   调用 `compute_traction_force` 计算**力边界**上的**牵引力**预测，并与目标值计算误差（`loss_force`）。
>     -   通过超参数 `alpha_b`、`alpha_e` 和 `alpha_force` 对三类损失进行加权求和，得到最终的总损失。这些权重严格遵循“代码一”的默认值（均为 1）。
> -   **用途**：驱动神经网络在训练过程中同时满足**翼型结构**的位移边界、力边界和内部物理方程。

#### 代码单元 6：训练循环与优化

这个代码块展示了 `AirfoilStructuralPINN` 类中用于执行**训练过程**的方法 `train` 和 `solve_Adam`。它实现了基于 Adam 优化器的迭代训练循环，并包括日志打印。

```python
class AirfoilStructuralPINN: # ... (部分代码省略，仅展示相关方法)
    # ...
    def train(self, num_epoch=1000, lr=0.001, optimizer=None, scheduler=None, batchsize=None): # lr 严格保持和代码一一致
        if optimizer is not None:
            self.opt = optimizer # 使用外部优化器
        else:
            self.opt = torch.optim.Adam(params=self.net.parameters(), lr=lr, weight_decay=0) # 否则创建新的 Adam 优化器

        self.solve_Adam(self.fwd_computing_loss_3d, num_epoch, batchsize, scheduler)

    def solve_Adam(self, loss_func, num_epoch=1000, batchsize=None, scheduler=None):
        for epoch_id in range(num_epoch): # 迭代训练指定轮次
            loss, losses = loss_func() # 计算总损失及各项子损失
            loss.backward() # 反向传播，计算梯度
            self.opt.step() # 更新神经网络参数
            self.opt.zero_grad() # 清零梯度，为下一轮迭代做准备
            if scheduler: # 如果有学习率调度器，则更新学习率
                scheduler.step()

            # 每 100 个 Epoch 打印一次日志
            if epoch_id == 0 or (epoch_id + 1)%100 == 0:
                self.print_log(loss, losses, epoch_id, num_epoch)

    def print_log(self, loss, losses, epoch_id, num_epoch):
        # 辅助函数：获取当前学习率
        def get_lr(optimizer): # ...
        print("current lr is {}".format(get_lr(self.opt)))
        # 格式化打印各项损失值和总损失
        print(f"Epoch: {epoch_id + 1}/{num_epoch}, LR: {current_lr:.1e}, "
              f"Loss[Total]: {loss.detach().cpu().item():.3e}, "
              f"Loss[Eq]: {eq_loss:.3e}, "
              f"Loss[BC]: {bc_loss:.3e}, "
              f"Loss[Force]: {force_loss:.3e}")


# ============ MAIN TRAINING FUNCTION ============
def train_airfoil_model(net_params=None, loop=0):
    # 材料参数设置（严格保持和代码一一致）
    E = 100
    nu = 0.3

    # 神经网络和训练参数设置（严格保持和代码一一致）
    N_neu = 50
    lam_bcs = 1
    lam_equ = 1
    lam_force = 1 # 与代码一中的其他损失权重保持一致
    N_f_eq_points = 20000 # 域内方程点的数量
    N_HLayer = 10
    learning_rate = 0.001 # 初始学习率

    # 创建 PINN 实例
    PINN = AirfoilStructuralPINN(
        E=E, nu=nu, layers=N_HLayer, hidden_size=N_neu,
        bc_weight=lam_bcs, eq_weight=lam_equ, force_weight=lam_force, # force_weight 也传递
        net_params=net_params
    )

    # ... (数据加载和设置逻辑)

    # 多阶段训练策略
    # 原始代码一的 train.py 仅运行1个 epoch，此处为了实际效果保留多阶段训练。
    # 学习率则严格依据代码一中 PINN 初始化时的默认学习率（并在此基础上进行衰减）。
    print("\n=== 开始训练 ===")

    # 阶段 1
    print("阶段1: 2000 Epochs, LR=0.001")
    PINN.train(num_epoch=2000, lr=learning_rate)

    # 阶段 2
    print("阶段2: 2000 Epochs, LR=0.0002") # 学习率衰减 (0.001 * 0.2)
    PINN.train(num_epoch=2000, lr=learning_rate * 0.2)

    # 阶段 3
    print("阶段3: 1000 Epochs, LR=0.00004") # 学习率衰减 (0.001 * 0.04)
    PINN.train(num_epoch=1000, lr=learning_rate * 0.04)

    total_epochs = 2000 + 2000 + 1000
    print(f"\n训练完成！总Epochs: {total_epochs}")

    # ... (评估和保存模型逻辑)
```

> 💡 **解读：**
>
> -   **功能**：实现 PINN 模型的端到端训练过程。
> -   **核心**：
>     -   `solve_Adam` 是核心优化循环，执行梯度计算 (`loss.backward()`)、参数更新 (`self.opt.step()`) 和梯度清零 (`self.opt.zero_grad()`)。
>     -   `train_airfoil_model` 函数负责设置 PINN 实例、加载**翼型结构**数据，并按照预设的多个学习率阶段和 Epoch 数量进行训练。
>     -   学习率 `lr` 严格遵循“代码一”的默认值 0.001，并在后续阶段进行阶梯衰减，以提高收敛性。
> -   **用途**：使神经网络参数收敛到最佳状态，从而预测出满足物理约束的**翼型位移场**。

#### 代码单元 7：3D 位移场和应力可视化 (evaluate)

这个代码块展示了 `AirfoilStructuralPINN` 类中用于**评估模型性能和进行 3D 可视化**的方法 `evaluate`。它计算预测解与参考解的相对 L2 误差（如果提供），并绘制三维散点图来展示**翼型结构**的位移场、总位移大小和 von Mises 应力分布。

```python
class AirfoilStructuralPINN: # ... (部分代码省略，仅展示相关方法)
    # ...
    def evaluate(self, x: np.ndarray, y: np.ndarray, z: np.ndarray,
                 u_ref: Optional[np.ndarray]=None, v_ref: Optional[np.ndarray]=None, w_ref: Optional[np.ndarray]=None):
        # 获取预测位移
        u_pred, v_pred, w_pred = self.predict(x, y, z)

        # ... (计算相对 L2 误差的逻辑，如果提供参考解)

        # --- 3D 可视化部分 ---
        fig = plt.figure(figsize=(20, 14)) # 创建一个大图，包含多个子图

        # 1-3. 位移分量可视化 (U, V, W)
        # ... (绘制 U, V, W 位移分量的 3D 散点图)
        # 强调“翼型位移”和“X,Y,Z方向”

        # 4. 位移大小可视化
        displacement_mag = np.sqrt(u_flat**2 + v_flat**2 + w_flat**2)
        # ... (绘制位移大小的 3D 散点图)

        # 5. 训练历史损失曲线
        if self.loss_sum_all:
            # ... (绘制总损失、方程损失、位移BC损失的半对数图)
            # 强调损失项包含“力BC损失”

        # 6. 翼型几何形状
        # ... (绘制翼型几何的 3D 散点图)
        # 强调“翼型几何”

        # 7. von Mises 应力预测
        if hasattr(self, 'x_f'): # 假设平衡方程点是域内应力计算点
            # ... (计算 von Mises 应力并在随机采样点绘制 3D 散点图)
            # 强调“von Mises应力”

        # 8. 统计信息
        ax8 = fig.add_subplot(2, 4, 8)
        ax8.axis('off')
        stats_text = f"""
翼型分析统计:
# ... (位移范围、最大位移、材料参数等)
PINN训练参数:
位移BC权重 = {self.alpha_b}
方程PDE权重 = {self.alpha_e}
力BC权重 = {self.alpha_force} # 强调力BC权重
        """
        ax8.text(0.1, 0.9, stats_text, transform=ax8.transAxes, fontsize=10,
                verticalalignment='top', fontfamily='monospace')

        plt.tight_layout(rect=[0, 0, 1, 0.98])
        plt.suptitle("3D 翼型弹性力学 PINN 结果", fontsize=16)
        plt.savefig('airfoil_pinn_results.png', dpi=300, bbox_inches='tight')
        plt.show()
```

> 💡 **解读：**
>
> -   **功能**：对训练好的 PINN 模型进行性能评估（通过计算相对 L2 误差）和可视化。
> -   **核心**：
>     -   通过 `neural_net_u` 获取模型在评估点上的预测位移。
>     -   绘制位移分量 (U, V, W) 及其大小，直观展示**翼型结构**的变形。
>     -   绘制训练损失历史，包括总损失、方程损失、**位移边界损失**和**力边界损失**。
>     -   计算并绘制 von Mises 应力分布，提供结构受力情况的反馈。
> -   **用途**：直观展示模型的预测效果，并提供量化误差指标，便于分析和比较。

## 结果示例

### 翼型位移和损失函数loss结果图

这些图展示了 PINN 模型预测的三维**翼型位移场** $(u, v, w)$ ，以及3D 弹性力学 PINN 预测的**翼型结构**损失函数loss结果。

|                     ![img](./viz/2.png)                      |
| :----------------------------------------------------------: |
| **Fig. 2** 3D 弹性力学 PINN 预测的**翼型位移场**$(u, v, w)$结果 |

|                     ![img](./viz/3.png)                      |
| :----------------------------------------------------------: |
| **Fig. 2** 3D 弹性力学 PINN 预测的**翼型结构**损失函数loss结果 |

## 贡献与许可证

感谢您对本项目 3D 弹性力学 PINN 求解器在**翼型结构**应用中的关注和学习！您可以根据实际需求调整材料参数、神经网络结构、损失权重，或将其拓展到更复杂的弹性力学问题（如塑性、大变形、**不同翼型设计**、**气动弹性分析**等）。

**贡献者：**

-   Yang Zhang

**许可证：** 本文内容及代码版权归硒钼科技(北京)所有。更多信息请访问 [Science42](https://www.science42.tech/#/index)。