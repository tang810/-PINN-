
<!-- text："PINNs电磁参数反演"
area: "本项目基于物理信息神经网络（PINNs）实现二维大地电磁TM模式下的电磁参数反演，通过将麦克斯韦方程嵌入损失函数，构建了线性标量反演与空间分布反演两种模型。前者将电阻率倒数τ作为标量参数优化，适用于均匀介质；后者通过系数网络CoefNet学习τ的空间分布，可处理非均匀场景。项目验证了PINNs在电磁参数反演中的有效性，为地下结构探测、材料识别等提供了新方法。"  
tags: ["电磁参数反演", "大地电磁", "TM模式"] -->
# 基于 PINNs 的电磁场关键参数定量反演

本教程基于物理信息神经网络（PINNs）实现二维大地电磁TM模式下的电磁参数反演，结合PyTorch代码演示如何将物理方程嵌入神经网络训练，实现对电阻率分布的高效反演。通过两种模型结构设计，分别解决均匀介质标量参数反演与非均匀介质空间分布反演任务。

- **核心问题**：  
  - 正向建模：求解二维空间内电磁场分布（$H_x$）。  
  - 逆向反演：基于电磁场观测数据，反推电阻率参数$\tau$（$\tau=1/\sigma$）的标量值或空间分布。  

- **预期输出**：  
  - 标量反演：优化后的$\tau$值及电磁场分布云图。  
  - 空间分布反演：$\tau$的二维分布矩阵、电磁场分布云图。  

---
## 问题背景  
### 应用场景  
在地球物理勘探、无损检测等领域，需通过电磁场观测数据反演地下介质的电阻率分布，传统方法依赖复杂正演模型与迭代优化，计算成本高且精度受限。PINNs通过将麦克斯韦方程等物理约束嵌入损失函数，实现“数据+物理”的端到端反演，无需显式构建正演模型，适用于复杂介质场景。

| ![pytorchES - Real and Imaginary](https://www.science42.tech/cases/caseMarkdown/用于矿产勘探的PINN大地电磁反演/viz/b1.png) |
|:--:|
| **Fig.1** 背景图  |   

---
## 环境依赖  
- **Python ≥3.8**  
- **PyTorch ≥1.12**  
- **NumPy, Matplotlib**  

安装依赖：  
```bash
pip install torch numpy matplotlib
```  

---
## 数学物理模型  
地球电磁场的物理建模基础是 **Maxwell 方程组**：

$$
\begin{aligned}
\nabla \times \mathbf{E} &= i\mu \omega \mathbf{H} \\\\
\nabla \times \mathbf{H} &= \sigma \mathbf{E} \\\\
\nabla \cdot (\epsilon \mathbf{E}) &= 0 \\\\
\nabla \cdot (\mu \mathbf{H}) &= 0
\end{aligned}
$$

为建模二维情形，假设地质构造在 $x$ 方向均匀，$y$ 为水平方向，$z$ 垂直向下，将 Maxwell 方程展开后有：

$$
\nabla \times \mathbf{E} = i\mu\omega \mathbf{H}：
\begin{cases}
\frac{\partial E_z}{\partial y} - \frac{\partial E_y}{\partial z} = i\omega\mu H_x, \quad
\frac{\partial E_x}{\partial z} - \frac{\partial E_z}{\partial x} = i\omega\mu H_y, \quad
\frac{\partial E_y}{\partial x} - \frac{\partial E_x}{\partial y} = i\omega\mu H_z
\end{cases}
$$

$$
\nabla \times \mathbf{H} = \sigma \mathbf{E}：
\begin{cases}
\frac{\partial H_z}{\partial y} - \frac{\partial H_y}{\partial z} = \sigma E_x, \quad
\frac{\partial H_x}{\partial z} - \frac{\partial H_z}{\partial x} = \sigma E_y, \quad
\frac{\partial H_y}{\partial x} - \frac{\partial H_x}{\partial y} = \sigma E_z
\end{cases}
$$

针对二维情况，假设对 $x$ 的导数项为 0，导出两种极化模式：

### TE 模式：

$$
\begin{cases}
\frac{\partial H_z}{\partial y} - \frac{\partial H_y}{\partial z} = \sigma E_x , \quad
H_y = \frac{1}{i \omega \mu} \frac{\partial E_x}{\partial z}, \quad
H_z = -\frac{1}{i \omega \mu} \frac{\partial E_x}{\partial y}
\end{cases}
$$

### TM 模式：

$$
\begin{cases}
\frac{\partial E_x}{\partial y} - \frac{\partial E_y}{\partial z} = i \omega \mu H_x, \quad
E_y = \frac{1}{\sigma} \frac{\partial H_x}{\partial z}, \quad
E_z = -\frac{1}{\sigma} \frac{\partial H_x}{\partial y}
\end{cases}
$$

以 TM 模式为例，将三个表达式代入整理后可得：

$$
\frac{\partial}{\partial y} \left( \frac{1}{\sigma} \frac{\partial H_x}{\partial y} \right) + 
\frac{\partial}{\partial z} \left( \frac{1}{\sigma} \frac{\partial H_x}{\partial z} \right) + 
i \omega \mu H_x = 0
$$

设：

$$
H_x = u,\quad \tau = \frac{1}{\sigma},\quad \lambda = i \omega \mu
$$

则方程形式转化为经典的复系数扩散-吸收型方程：

$$\nabla \cdot (\tau \nabla u) + \lambda u = 0$$

该形式适用于 PINN 建模，便于对 $\sigma$ 进行反演估计。

### 边界条件  
采用Dirichlet边界条件（示例）：  
$$
u(y,z)\big|_{\partial\Omega} = \cos(y)
$$  

---
## 模型一：线性标量反演  
 
- **主网络（PINN）**：输入坐标$(y,z)$，输出磁场分量$u=H_x$，采用全连接神经网络，激活函数为Tanh。  
- **标量参数**：$\tau$作为可训练标量，与网络参数联合优化。  
#### 代码单元 1：网络结构
```python
class PINN(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.Linear(input_dim, hidden_dim),
            *[layer for _ in range(num_layers-1) for layer in (
                nn.Linear(hidden_dim, hidden_dim),
                nn.Tanh()
            )],
            nn.Linear(hidden_dim, output_dim)
        ])
    
    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x
```  

### 损失函数  
包含PDE残差、边界损失与数据损失（若有精确解）：  
$$
\mathcal{L} = \lambda_{\text{pde}} \cdot \text{MSE}(\text{Res}) + \lambda_{\text{bc}} \cdot \text{MSE}(\text{BC}) + \lambda_{\text{data}} \cdot \text{MSE}(\text{Data})
$$  
其中PDE残差$\text{Res} = \nabla \cdot (\tau \nabla u) + \lambda u$，通过自动微分计算梯度。  

#### 代码单元 2：训练流程 
```python
# 初始化标量τ
tau = torch.tensor(0.1, requires_grad=True)
# 优化器同时更新网络参数与τ
optimizer = torch.optim.Adam([*model.parameters(), tau], lr=0.001)

for epoch in range(5000):
    loss = model_loss(model, tau, points)
    loss.backward()
    optimizer.step()
```  

---
## 模型二：空间分布反演（PINN-Recover）  
 
- **主网络（PINN）**：同模型一，预测$H_x$分布。  
- **系数网络（CoefNet）**：输入坐标$(y,z)$，输出空间变化的$\tau(y,z)$，结构与主网络一致。  
#### 代码单元 3：空间分布反演网络
```python
class CoefNet(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.Linear(input_dim, hidden_dim),
            *[layer for _ in range(num_layers-1) for layer in (
                nn.Linear(hidden_dim, hidden_dim),
                nn.Tanh()
            )],
            nn.Linear(hidden_dim, output_dim)
        ])
    
    def forward(self, x):
        return self.layers(x)
```  

### 损失函数  
与模型一类似，但$\tau$由CoefNet输出，需计算其空间梯度：  
$$
\tau = \text{CoefNet}(x,y), \quad \text{Res} = \nabla \cdot (\tau \nabla u) + \lambda u
$$  

#### 代码单元 4：空间分布反演训练
```python
# 初始化系数网络
coef_net = CoefNet(input_dim=2, hidden_dim=50, output_dim=1, num_layers=3)
# 优化器同时更新主网络与系数网络参数
optimizer = torch.optim.Adam([*model.parameters(), *coef_net.parameters()], lr=0.001)

for epoch in range(5000):
    loss = model_loss(model, coef_net, points)
    loss.backward()
    optimizer.step()
```  

---
## 关键代码解析  
生成二维网格点（-1到1区间），用于训练与可视化：
#### 代码单元 5：数据生成
```python
def generate_data(num_points):
    x = torch.linspace(-1, 1, num_points)
    y = torch.linspace(-1, 1, num_points)
    X, Y = torch.meshgrid(x, y, indexing='xy')
    return torch.stack([X.flatten(), Y.flatten()], dim=1)
```  

从网格点中提取边界点（x=±1或y=±1）： 
#### 代码单元 6：边界条件提取 
```python
def extract_boundary_points(points):
    bc_mask = (points[:,0] == -1) | (points[:,0] == 1) | (points[:,1] == -1) | (points[:,1] == 1)
    return points[bc_mask]
```  

---
## 可视化结果  
### 标量反演（模型一）  

|![pytorchES - Real and Imaginary](https://www.science42.tech/cases/caseMarkdown/用于矿产勘探的PINN大地电磁反演/viz/111.jpg)|
|:--:|
| **Fig.2** 标量$τ$反演结果  |

- **左图**：$τ$初值0.1 
- **右图**：$τ$初值1 

说明预测结果依赖于初值。
实现该结果可视化的代码如下：
#### 代码单元 7：标量反演结果可视化

```python
# 可视化结果
    with torch.no_grad():
        u_pred = trained_model(points)
        tau_pred = trained_tau

    x = points[:, 0].detach().numpy()
    y = points[:, 1].detach().numpy()
    u_pred = u_pred.detach().numpy().flatten()

    plt.figure(figsize=(12, 6))
    plt.subplot(1, 2, 1)
    plt.scatter(x, y, c=u_pred, cmap='viridis')
    plt.colorbar()
    plt.title('Predicted u')
    plt.subplot(1, 2, 2)
    plt.scatter(x, y, c=np.full_like(x, trained_tau.item()), cmap='viridis')
    plt.colorbar()
    plt.title(f'Predicted tau = {trained_tau.item():.4f}')
    plt.show()
```
---
### 空间分布反演（模型二）  

|![pytorchES - Real and Imaginary](https://www.science42.tech/cases/caseMarkdown/用于矿产勘探的PINN大地电磁反演/viz/main_page.png)|
|:--:|
| **Fig.3** 空间分布反演结果  |

实现该结果可视化的代码如下：
#### 代码单元 8：空间分布反演结果可视化

```python
# 可视化结果
    with torch.no_grad():
        u_pred = trained_model(points)
        tau_pred = trained_coef_net(points)

    x = points[:, 0].detach().numpy()
    y = points[:, 1].detach().numpy()
    u_pred = u_pred.detach().numpy().flatten()
    tau_pred = tau_pred.detach().numpy().flatten()

    plt.figure(figsize=(12, 6))
    plt.subplot(1, 2, 1)
    plt.scatter(x, y, c=u_pred, cmap='viridis')
    plt.colorbar()
    plt.title('Predicted u')
    plt.subplot(1, 2, 2)
    plt.scatter(x, y, c=tau_pred, cmap='viridis')
    plt.colorbar()
    plt.title('The resistance distribution inverted based on the magnetic field')
    plt.show()
```
---
## 对比分析  
| 模型特性         | 线性标量反演               | 空间分布反演（PINN-Recover） |  
|------------------|----------------------------|------------------------------|  
| **τ表示**        | 单一标量                   | 坐标相关函数（二维矩阵）     |  
| **适用场景**     | 均匀介质                   | 非均匀介质（如分层地质）     |  
| **网络结构**     | 单一主网络                 | 主网络+系数网络              |  
| **计算复杂度**   | 低（参数少）               | 高（双网络训练）             |  
| **反演能力**     | 仅能识别全局参数           | 可捕捉空间异质性             |  

---
## 总结与建议  
- **优势**：  
  - 无需传统正演模型，降低计算成本；  
  - 可同时反演场分布与参数分布，适用于多物理场问题；  
  - 支持扩展至三维场景与多参数反演（如介电常数$\varepsilon$、磁导率$\mu$）。  

- **局限性**：  
  - 依赖高质量边界条件与观测数据；  
  - 空间分布反演需更多计算资源，训练时间较长。  

- **实践建议**：  
  - 均匀介质场景优先使用模型一；  
  - 复杂地质结构或参数剧烈变化场景采用模型二，并增加训练数据量与网络层数。  

---
## 主函数
#### 代码单元 9：主函数与运行
```python
if __name__ == "__main__":
    # 标量反演示例
    model = PINN(input_dim=2, hidden_dim=50, output_dim=1, num_layers=3)
    points = generate_data(num_points=100)
    tau = torch.tensor(0.1, requires_grad=True)
    trained_model, trained_tau = train(model, tau, points, num_epochs=5000, lr=0.001)
    
    # 空间分布反演示例
    coef_net = CoefNet(input_dim=2, hidden_dim=50, output_dim=1, num_layers=3)
    trained_model, trained_coef_net = train(model, coef_net, points, num_epochs=5000, lr=0.001)
```  

**贡献者：**  
- Junlin X.

**许可证：**  
本项目代码遵循 [GNU 通用公共许可证 第三版（GPLv3）](https://www.gnu.org/licenses/gpl-3.0.html)。您可以自由使用、修改和分发该代码，但需保留原始版权声明，并在分发时提供相同的许可证。

版权 © 硒钼科技（北京）。更多信息请访问 [Science42](https://www.science42.tech/#/index)。