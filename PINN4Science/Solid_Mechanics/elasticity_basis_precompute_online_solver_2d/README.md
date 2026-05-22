<!-- 
text: "参数化 PINN：二维弹性力学基函数预计算与在线求解",
area: "本项目旨在解决二维弹性力学问题中的参数化挑战，通过创新的参数化物理信息神经网络（GPT-PINN）方法实现高效求解。
针对传统PINN每次参数变化需重新训练的巨大计算开销，GPT-PINN将求解分解为离线预计算基函数和在线优化元网络两个阶段，以快速逼近新参数下的解。
项目解决具有解析解的二维线性弹性力学问题，预测域内任意点的位移场 (u_x, u_y) 和应力张量分量 ($\sigma_{xx}$, $\sigma_{yy}$, $\sigma_{xy})$ ",
tags: [ "Parametric PINN", "二维弹性力学", "GPT-PINN", "基函数方法", "应力位移预测" ]
-->

# 参数化 PINN：二维弹性力学基函数预计算与在线求解

## 项目概述

本项目旨在解决二维弹性力学问题中的参数化挑战，通过创新的**参数化物理信息神经网络 (Parametric Physics-Informed Neural Network, GPT-PINN)** 方法实现高效求解。传统的物理信息神经网络（PINN）通常针对单个特定参数（如载荷强度）下的偏微分方程进行训练，当问题依赖于连续参数时，每次参数变化都需要重新训练完整的PINN，导致巨大的计算开销。

GPT-PINN 将求解过程分解为两个高效阶段：离线预计算阶段训练一系列标准PINN模型作为基函数，在线优化阶段通过轻量级元网络学习基函数的线性组合来快速逼近新参数值下的解。项目解决具有解析解的二维线性弹性力学问题，预测域内任意点的位移场 $(u_x, u_y)$ 和应力张量分量 $(\sigma_{xx}, \sigma_{yy}, \sigma_{xy})$。

| ![img](https://www.science42.tech/cases/caseMarkdown/二维弹性力学基函数预计算与在线求解/viz/1a.png)           |
|:--:|
| **Fig.1** 离线PINN预测的位移场 | 


| ![img](https://www.science42.tech/cases/caseMarkdown/二维弹性力学基函数预计算与在线求解/viz/1c.jpeg)          |
|:--:|
|**Fig.2** GPT-PINN预测的位移场 |

## 环境与依赖

项目基于PyTorch框架开发，主要依赖包括：

- Python ≥ 3.8
- PyTorch ≥ 1.10 (推荐使用 DTYPE = torch.float64)
- NumPy
- Matplotlib
- pyDOE2 (用于拉丁超立方抽样)
- argparse (命令行参数解析)

以上依赖可通过 `requirements.txt` 一键安装：

```bash
pip install -r requirements.txt
```

## 快速安装

```bash
# 建议使用虚拟环境
conda create -n gpt_pinn_elasticity python=3.9
conda activate gpt_pinn_elasticity
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install numpy matplotlib pyDOE2
```

## 快速开始

本项目通过命令行参数控制不同的操作模式。主要支持以下运行模式：

### 训练模式

执行完整的训练流程：首先进行离线预计算生成基函数，然后进行在线训练以优化元网络系数。

```bash
python main.py --mode train --num_basis 20 --offline_epochs 3000 --offline_lr 1e-2 --gpt_steps 500 --gpt_lr 1e-3 --device cuda:0 --seed 123
```

### 测试模式 (评估性能)

在训练完成后，测试 GPT-PINN 在特定 $Q$ 值下的性能：

```bash
python main.py --mode test --Q_test_val 4.0 --basis_path parametric_basis_with_states.pt --gpt_steps 500 --gpt_lr 1e-3 --device cuda:0
```

### 预测并绘图模式

对指定 $Q$ 值，使用训练好的 GPT-PINN 预测并绘制位移和应力场：

```bash
python main.py --mode predict_and_plot --Q_predict_val 4.0 --basis_path parametric_basis_with_states.pt --gpt_steps 500 --gpt_lr 1e-3 --device cuda:0 --seed 123
```

### 系数可视化模式

绘制所有训练过的 $Q$ 值对应的 GPT-PINN 系数曲线：

```bash
python main.py --mode plot --coeffs_dir ckpts_coeffs_parametric
```

## 数学背景

本项目解决的二维线性弹性力学问题在单位正方形域 $\Omega = [0,1] \times [0,1]$ 内定义，通过参数化PINN方法实现对不同载荷强度 $Q$ 下的快速求解。

### 物理约束

1. **拉梅常数 (Lamé constants)**
    对于给定的杨氏模量 $E_{\text{scaled}}$ 和泊松比 $\nu$，可通过以下公式计算拉梅常数 $\lambda$ 和剪切模量 $\mu$：

$$ 
\lambda = \frac{E_{\text{scaled}}\nu}{(1+\nu)(1-2\nu)} 
$$

$$ 
\mu = \frac{E_{\text{scaled}}}{2(1+\nu)} 
$$

在代码中，默认值设置为 $E_{\text{scaled}} = 4.0/3.0$ 和 $\nu = 1.0/3.0$。

​	2.**小应变理论**

位移场 $(u_x, u_y)$ 的应变分量定义为：

$$ 
\varepsilon_{xx} = \frac{\partial u_x}{\partial x}, \quad \varepsilon_{yy} = \frac{\partial u_y}{\partial y}, \quad \varepsilon_{xy} = \frac{1}{2}\left(\frac{\partial u_x}{\partial y} + \frac{\partial u_y}{\partial x}\right) 
$$

​	3.**线性本构关系 (Hooke's Law)**

应力分量与应变分量的关系为：

$$ 
\sigma_{xx} = (\lambda + 2\mu)\varepsilon_{xx} + \lambda\varepsilon_{yy} 
$$

$$ 
\sigma_{yy} = (\lambda + 2\mu)\varepsilon_{yy} + \lambda\varepsilon_{xx} 
$$

$$ 
\sigma_{xy} = 2\mu\varepsilon_{xy} 
$$

​	4.**平衡方程**

在存在体力 $f_x, f_y$ 的情况下，静力平衡要求：

$$ 
\frac{\partial \sigma_{xx}}{\partial x} + \frac{\partial \sigma_{xy}}{\partial y} = f_x, \quad \frac{\partial \sigma_{xy}}{\partial x} + \frac{\partial \sigma_{yy}}{\partial y} = f_y 
$$

​	5.**边界条件**

模型求解的物理域有位移边界条件和应力边界条件，其中顶边界 $y=1$ 上的法向应力为参数化载荷：$\sigma_{yy}(x,1) = Q \sin(\pi x)$ .

​	6.**解析解**

本问题具有以下解析解，用于评估模型性能：

$$ u_x(x, y) = \cos(2\pi x) \sin(\pi y), \quad u_y(x, y) = \sin(\pi x) \frac{Q}{4} y^4 $$

#### 物理方程参数说明

| 参数                                                   | 含义                         | 默认值    |
| ------------------------------------------------------ | ---------------------------- | --------- |
| $E_{\text{scaled}}$                                    | 杨氏模量 (Young's modulus)   | `4.0/3.0` |
| $\nu$                                                  | 泊松比 (Poisson's ratio)     | `1.0/3.0` |
| $\lambda$                                              | 拉梅常数 (Lamé constant)     | —         |
| $\mu$                                                  | 剪切模量 (Shear modulus)     | —         |
| $u_x, u_y$                                             | 位移分量在 **x**, **y** 方向 | —         |
| $\varepsilon_{xx}, \varepsilon_{yy}, \varepsilon_{xy}$ | 应变张量分量                 | —         |
| $\sigma_{xx}, \sigma_{yy}, \sigma_{xy}$                | 应力张量分量                 | —         |
| $f_x, f_y$                                             | 体力分量                     | —         |
| $Q$                                                    | 载荷强度参数                 | —         |

### PINN 损失函数

为了将物理约束嵌入到神经网络训练中，我们在损失函数中引入PDE残差、本构关系和边界条件残差。

#### PDE 残差损失

$$ 
L_{\rm eq} = \frac{1}{N_{\rm col}} \sum_{(x,y) \in \Omega_{\rm col}} \left( \left(\frac{\partial \sigma_{xx}}{\partial x} + \frac{\partial \sigma_{xy}}{\partial y} - f_x\right)^2 + \left(\frac{\partial \sigma_{xy}}{\partial x} + \frac{\partial \sigma_{yy}}{\partial y} - f_y\right)^2 \right) 
$$

#### 本构关系损失

$$ 
L_{\rm const} = \frac{1}{N_{\rm col}} \sum_{(x,y) \in \Omega_{\rm col}} \left( (\sigma_{xx} - ((\lambda + 2\mu)\varepsilon_{xx} + \lambda\varepsilon_{yy}))^2 + (\sigma_{yy} - ((\lambda + 2\mu)\varepsilon_{yy} + \lambda\varepsilon_{xx}))^2 + (\sigma_{xy} - 2\mu\varepsilon_{xy})^2 \right) 
$$

#### 总损失函数

$$ 
\mathcal{L} = w_{\mathcal{eq}} L_{\mathcal{eq}} + w_{\mathcal{const}} L_{\mathcal{const}} + w_{\mathcal{bc_u}} L_{\mathcal{bc_u}} + w_{\mathcal{bc_s}} L_{\mathcal{bc_s}} 
$$

> 💡 **说明：**
>
> - PDE残差确保预测解满足弹性力学平衡方程
> - 本构关系损失强制满足材料的胡克定律
> - 边界损失确保位移和应力边界条件得到满足

### GPT-PINN 基函数生成

GPT-PINN的核心思想是将参数化问题分解为离线预计算和在线组合两个阶段。离线阶段在参数空间中选取若干代表性的 $Q$ 值，为每个 $Q$ 训练一个标准PINN，得到的网络输出作为基函数。

### 关键函数实现

#### 解析解函数

```python
def u_x_ext(x, y): 
    x_np = x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else x
    y_np = y.detach().cpu().numpy() if isinstance(y, torch.Tensor) else y
    return torch.tensor(np.cos(2 * pi_val * x_np) * np.sin(pi_val * y_np), dtype=DTYPE)

def u_y_ext(x, y, Q_val): 
    x_np = x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else x
    y_np = y.detach().cpu().numpy() if isinstance(y, torch.Tensor) else y
    return torch.tensor(np.sin(pi_val * x_np) * (Q_val / 4.0) * (y_np ** 4), dtype=DTYPE)
```

#### 数据生成函数

```python
def get_collocation_and_forces(Q_val, N_col=1000, seed_value=123, device_in=None):
    """生成内部搭配点和相应的体力"""
    np.random.seed(seed_value)
    Xc = lhs(2, N_col, criterion="center")
    x_col_np = xmin + (xmax - xmin) * Xc[:, 0:1]
    y_col_np = ymin + (ymax - ymin) * Xc[:, 1:2]
    xy_col_np = np.hstack([x_col_np, y_col_np])
    
    # 根据解析解计算体力（通过平衡方程反推）
    pi = pi_val
    term_lambda_equivalent_fx = (
        -4 * pi ** 2 * np.cos(2 * pi * x_col_np) * np.sin(pi * y_col_np) +
        pi * np.cos(pi * x_col_np) * Q_val * (y_col_np ** 3)
    )
    
    xy_col_t = torch.tensor(xy_col_np, dtype=DTYPE, device=device_in).requires_grad_(True)
    fx_col_t = torch.tensor(fx_np, dtype=DTYPE, device=device_in)
    fy_col_t = torch.tensor(fy_np, dtype=DTYPE, device=device_in)
    return xy_col_t, fx_col_t, fy_col_t
```

## 网络模型

`PINN` 类是本项目的核心神经网络模型，支持标准PINN模式和GPT-PINN模式。在标准模式下用作弹性力学问题的求解器，在GPT-PINN模式下通过元网络组合预计算的基函数。

### PINN 类实现

#### 网络架构设计

```python
class PINN(nn.Module):
    """
    Physics-Informed Neural Network for 2D elasticity problems.
    Can be used in two modes:
    1. Standard PINN mode (precomp=None): Uses a neural network to approximate solution
    2. GPT-PINN mode (precomp with basis functions): Uses a "network of networks" approach
    """
    def __init__(self, layers_config=None, precomp=None, dropout_p=0.0, disable_scaling_flag=False):
        super().__init__()
        self.precomp = precomp
        self.disable_scaling = disable_scaling_flag

        if precomp is None: 
            # Standard PINN mode - single neural network
            if layers_config is None: 
                self.layers_cfg = [2] + [20]*8 + [5] 
            else:
                self.layers_cfg = layers_config
            
            # Neural network architecture
            seq = []
            for i in range(len(self.layers_cfg)-2):
                seq += [nn.Linear(self.layers_cfg[i], self.layers_cfg[i+1]), nn.Tanh()]
                if dropout_p > 0:
                    seq += [nn.Dropout(dropout_p)]
            seq += [nn.Linear(self.layers_cfg[-2], self.layers_cfg[-1])]
            self.net = nn.Sequential(*seq)
        else: 
            # GPT-PINN mode - "network of networks" approach
            self.P_base = precomp["P"] 
            self.Rx_base = precomp["Rx"]
            self.Ry_base = precomp["Ry"]
            
            # Initialize coefficients (meta-network weights)
            self.c = nn.Parameter(torch.ones(self.P_base.shape[1], dtype=self.P_base.dtype))
```

#### GPT-PINN 前向传播

```python
def forward(self, xy=None, indices=None):
    if self.precomp is None: 
        # Standard PINN mode
        if xy is None:
            raise ValueError("xy must be provided in standard PINN mode")
        return self.net(self._scale_input(xy))
    else: 
        # GPT-PINN mode - combine basis functions with coefficients
        current_c_device = self.c.device
        P_on_device = self.P_base.to(current_c_device)
        
        if indices is not None: 
            # Use only specific indices of the precomputed basis
            P_subset = P_on_device[indices]
            return torch.einsum('pbf,b->pf', P_subset, self.c)
        else: 
            # Use all precomputed basis functions
            return torch.einsum('pbf,b->pf', P_on_device, self.c)
```

> 💡 **解读：**
>
> - **GPT模式**：通过学习基函数组合系数快速适应新参数
> - **标准模式**：传统PINN网络，用于离线预计算阶段
> - **自动微分**：利用PyTorch计算物理方程所需的各阶导数

> 🔍 **提示：**
>
> - 基函数数量影响精度和计算成本，建议根据参数复杂度调整
> - 元网络可扩展为多层结构以处理更复杂的参数依赖关系

## 模型训练与评估

本项目采用两阶段训练策略：离线预计算阶段生成基函数，在线优化阶段学习基函数组合系数。

### 离线预计算实现

离线预计算阶段训练多个独立的标准PINN，为不同的参数值生成基函数：

```python
def offline_precomp(num_basis_to_generate, pinn_epochs, base_lr_offline, device_str, basis_path):
    """Generate basis functions for GPT-PINN by training individual PINNs"""
    dev = torch.device(device_str)
    
    # Select parameter values for basis functions
    Q_vals_all = q_train.cpu().numpy()
    actual_num_basis = min(num_basis_to_generate, len(Q_vals_all))
    indices = np.linspace(0, len(Q_vals_all)-1, actual_num_basis, dtype=int)
    Q_sel = Q_vals_all[indices]

    # Initialize storage for basis function data
    P_list, Rx_list, Ry_list = [], [], []
    model_state_dicts = [] 

    for i, Q_basis_val in enumerate(Q_sel):
        print(f"[Precomp] Training basis {i+1}/{actual_num_basis} for Q = {Q_basis_val:.4f}")
        
        # Generate training data for this parameter value
        xy_c_t, fx_c_t, fy_c_t = get_collocation_and_forces(
            Q_basis_val, N_col=N_col_offline, seed_value=collocation_coord_seed, device_in=dev
        )
        
        # Create and train PINN for this parameter value
        net_single_q = PINN(layers_config=current_pinn_layers_cfg_used, precomp=None).to(dev)
        optimizer = optim.Adam(net_single_q.parameters(), lr=base_lr_offline)
        
        # Training loop
        for ep in range(1, pinn_epochs + 1):
            optimizer.zero_grad()
            loss = loss_fn_offline_pinn(net_single_q, xy_c_t, fx_c_t, fy_c_t, Xb_list, Ub_list)
            loss.backward()
            optimizer.step()
```

### 在线GPT-PINN求解

在线阶段为新的参数值优化基函数的组合系数，实现快速求解：

```python
def solve_gpt_for_Q(Q_new, basis_path, lr, steps, device_in):
    """Solve a parametric problem for a new Q value using GPT-PINN approach"""
    # Load precomputed basis
    precomp = torch.load(basis_path, map_location=device_in) 
    
    # Create GPT-PINN model with precomputed basis
    model_gpt = PINN(precomp=precomp).to(device_in) 
    
    # Prepare optimizer with adaptive learning rate scheduler
    optimizer = optim.Adam([model_gpt.c], lr=lr)
    scheduler = LambdaLR(optimizer, lr_lambda_gpt)

    # Generate collocation points and forces for this Q value
    xy_col_gpt, fx_gpt, fy_gpt = get_collocation_and_forces(
        Q_new, N_col=N_col_offline_loaded, seed_value=gpt_colloc_seed, device_in=device_in
    )
    
    # Training loop
    model_gpt.train()
    for step_idx in range(steps):
        optimizer.zero_grad()
        
        # Calculate PDE residual and boundary losses
        loss_r_gpt = model_gpt.loss_residual_gpt(xy_col_gpt, fx_gpt, fy_gpt) 
        loss_b_gpt = model_gpt.loss_bcs_gpt(Xb_list_gpt, Ub_list_gpt, N_col_offline_loaded)
        loss = loss_r_gpt + loss_b_gpt
        
        loss.backward()
        optimizer.step()
        scheduler.step()
        
    return model_gpt, loss_hist
```

### 性能评估

主要评估指标为位移场和应力场的 $L^2$ 相对误差：

$$ \text{Relative } L^2 \text{ Error} = \frac{|u_{\text{pred}} - u_{\text{exact}}|}{|u_{\text{exact}}|} $$

```python
def test_for_Q(Q_val, basis_path, lr_gpt_test, steps_gpt_test, device_in):
    """Test GPT-PINN performance for a specific Q value"""
    print(f"\n--- Testing GPT-PINN for Q = {Q_val:.4f} ---")
    
    # Solve GPT-PINN for this Q value
    model_gpt, _ = solve_gpt_for_Q(
        Q_new=Q_val, basis_path=basis_path, lr=lr_gpt_test, steps=steps_gpt_test, device_in=device_in
    )
    
    # Calculate exact solution for comparison
    Ux_exact = u_x_ext(X_all_eval_coords[:,0:1], X_all_eval_coords[:,1:2]).to(device_in)
    Uy_exact = u_y_ext(X_all_eval_coords[:,0:1], X_all_eval_coords[:,1:2], Q_val=Q_val).to(device_in)
    
    # Calculate relative L2 errors
    err_Ux = torch.linalg.norm(Ux_pred-Ux_exact) / torch.linalg.norm(Ux_exact)
    err_Uy = torch.linalg.norm(Uy_pred-Uy_exact) / torch.linalg.norm(Uy_exact)
    
    print(f"  Q={Q_val:.4f}|Rel.L2 err Ux:{err_Ux.item():.3e},Uy:{err_Uy.item():.3e}")
    return U_reconstructed_all_pts.cpu().numpy(), X_all_eval_coords.cpu().numpy(), err_Ux.item(), err_Uy.item()
```

## 结果可视化

本项目提供全面的可视化功能，包括位移云图、应力分布和误差分析，支持离线PINN和GPT-PINN结果的对比展示。

### 位移和应力场可视化

位移云图展示了结构在载荷作用下的变形模式，包括 $u_x$ 和 $u_y$ 分量的空间分布：

```python
def plot_solution_fields_matching_reference(model_outputs_nn, X_plot_coords_np, Y_plot_coords_np, Q_val_plot):
    """Plot predicted solution fields and compare with analytical solution"""
    # Reshape predicted fields to match coordinates grid
    target_shape = X_plot_coords_np.shape 
    Ux_nn = model_outputs_nn[:, 0].reshape(target_shape)
    Uy_nn = model_outputs_nn[:, 1].reshape(target_shape)
    Sxx_nn = model_outputs_nn[:, 2].reshape(target_shape)
    Syy_nn = model_outputs_nn[:, 3].reshape(target_shape)
    Sxy_nn = model_outputs_nn[:, 4].reshape(target_shape)
    
    # Get exact solution for comparison
    Ux_exact_np = u_x_ext_np_local(X_plot_coords_np, Y_plot_coords_np)
    Uy_exact_np = u_y_ext_np_local(X_plot_coords_np, Y_plot_coords_np, Q_val_plot)

    # Plot displacements and errors
    fig_disp, axes_disp = plt.subplots(2, 3, figsize=(18, 10))
    fig_disp.suptitle(f"Predictions & Errors (Q={Q_val_plot:.2f})", fontsize=16)
    
    # u_x plots
    im = axes_disp[0,0].pcolormesh(X_plot_coords_np, Y_plot_coords_np, Ux_nn, cmap="jet", shading="gouraud")
    fig_disp.colorbar(im, ax=axes_disp[0,0])
    axes_disp[0,0].set_title("$u_x$ (NN)")
    
    plt.savefig(f"displacement_plots_Q_{Q_val_plot:.2f}.png", dpi=300)
    plt.show()
```

| ![img](https://www.science42.tech/cases/caseMarkdown/二维弹性力学基函数预计算与在线求解/viz/1b.jpg) |    
| :--: |
| **Fig.3** 离线PINN应力场预测 ｜

| ![img](https://www.science42.tech/cases/caseMarkdown/二维弹性力学基函数预计算与在线求解/viz/1d.jpg)         |
| :--: |
| **Fig.4** GPT-PINN应力场预测 |

### GPT-PINN系数分析

展示元网络学习到的基函数组合系数随参数 $Q$ 的变化规律：

```python
def plot_coefficients(coeffs_data_path):
    """Plot GPT-PINN coefficients (meta-network weights) vs Q values"""
    coeffs_dict_all_q = torch.load(coeffs_data_path, map_location="cpu")
    
    # Sort Q values for consistent plotting
    Qs_sorted = sorted(coeffs_dict_all_q.keys())
    
    # Extract and process coefficients data
    Cs_list = []
    for q_val in Qs_sorted:
        c_tensor = coeffs_dict_all_q[q_val]
        if isinstance(c_tensor, torch.Tensor): 
            c_vec = c_tensor.cpu().numpy().squeeze()
        Cs_list.append(c_vec)
        
    # Plot coefficients vs Q values
    Cs_np_array = np.stack(Cs_list, axis=0)
    plt.figure(figsize=(10,6))
    for i in range(Cs_np_array.shape[1]): 
        plt.plot(processed_Qs, Cs_np_array[:,i], marker="o", ls="-", ms=4, label=f"$c_{i}$")
    
    plt.xlabel("$Q$")
    plt.ylabel("$c_i$")
    plt.title(f"GPT Coefficients vs $Q$ ({Cs_np_array.shape[1]} basis)")
    plt.legend()
    plt.grid(True)
    plt.savefig("gpt_coeffs_vs_Q.png", dpi=300)
    plt.show()
```

| ![img](https://www.science42.tech/cases/caseMarkdown/二维弹性力学基函数预计算与在线求解/viz/1e.jpg)                      |
| :--:|
| **Fig.5** GPT-PINN 系数 $c_i$ 随 $Q$ 变化 |

## 命令行参数说明

项目支持丰富的命令行参数配置，主要参数如下：

### 基本运行参数

- `--mode`: 运行模式 (train/test/plot/inspect/predict_and_plot)
- `--device`: 计算设备 (cuda:0/cpu)
- `--seed`: 随机种子

### 离线预计算参数

- `--num_basis`: 基函数数量 (默认20)
- `--offline_epochs`: 离线训练轮数 (默认3000)
- `--offline_lr`: 离线学习率 (默认1e-2)
- `--offline_arch_depth`: 网络深度 (默认8)
- `--offline_arch_width`: 网络宽度 (默认20)

### 在线GPT-PINN参数

- `--gpt_lr`: GPT学习率 (默认1e-3)
- `--gpt_steps`: GPT训练步数 (默认500)


## 贡献与许可证

恭喜您完成本项目的学习！您可以根据实际需求调整参数、修改代码结构或拓展到其他参数化 PDE 问题。本项目展示了参数化物理信息神经网络在弹性力学问题中的强大应用潜力。

**贡献者：**

- Yang Zhang

**许可证：**  
本项目代码遵循 [GNU 通用公共许可证 第三版（GPLv3）](https://www.gnu.org/licenses/gpl-3.0.html)。您可以自由使用、修改和分发该代码，但需保留原始版权声明，并在分发时提供相同的许可证。

版权 © 硒钼科技（北京）。更多信息请访问 [Science42](https://www.science42.tech/#/index)。