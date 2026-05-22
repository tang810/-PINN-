




<!-- 项目名称为一级header ： # -->
# 地质地球化学元素异常分布智能生成系统
<!-- 项目概述：二级Header ：## -->
## 项目概述

GeoChatBot 地质元素异常图生成器是一款基于插值算法的地质数据可视化工具，支持通过反距离权重法（IDW）和克里金插值法生成地质元素的空间分布异常图。核心功能包括：
- 对稀疏地质元素数据（如 Cu、Au 等）进行空间插值
- 生成交互式地图可视化异常分布
- 支持地图测距、定位及区域绘制分析

### 解决的核心问题：
地质勘探中稀疏采样点的空间分布预测，通过插值算法实现元素浓度的连续场可视化，辅助地质异常识别。

### 预期输出：
- 元素浓度分布云图（IDW / 克里金）
- 交互式地图（支持缩放、测距、定位）

## 问题背景
### 场景实例化

在地质勘探领域，准确了解地下地质元素的空间分布情况对于矿产资源的勘查、地质灾害的预测以及环境评估等工作至关重要。然而，由于地质勘探工作的复杂性和高成本，实际获取的地质元素数据往往是稀疏的，仅来自有限数量的采样点。这些稀疏的采样数据难以全面、准确地反映地质元素在整个区域内的连续分布特征，给地质研究和决策带来了巨大挑战。此外，现有的地质数据可视化工具往往缺乏交互性，难以满足地质工作者在实际工作中对数据进行深入分析和探索的需求。地质工作者需要一种能够生成交互式地图的工具，通过缩放、测距、定位等功能，直观地观察地质元素的分布异常情况，从而更好地进行地质分析和决策。

|![pytorchES - Real and Imaginary](https://www.science42.tech/cases/caseMarkdown/地质勘探中矿产元素异常分布模拟/viz/12321.png)|
|:--:|
| **Fig.1** 场景图  |

GeoChatBot 地质元素异常图生成器正是为了解决上述问题而开发的。它利用先进的插值算法，能够对稀疏的地质元素数据进行空间插值，生成地质元素的连续场可视化异常图。同时，该工具还提供了交互式地图功能，支持地质工作者进行缩放、测距、定位等操作，大大提高了地质数据的分析效率和准确性。




## 环境与依赖

<!-- 1.Python版本和需要的库 -->
- Python ≥3.8
- streamlit==1.23.1
- streamlit-chat==0.0.2
- langchain==0.1.0
- numpy==1.26.0
- pandas==2.1.1
- scipy==1.11.1
- folium==0.14.0
- scikit-learn==1.3.2
- streamlit-folium==0.12.3

<!-- 保留 -->
以上依赖可通过 `requirements.txt` 一键安装：



#### 代码单元 1：安装依赖库



```python
# 安装依赖（CPU版本）
pip install -r requirements.txt

# 如需GPU加速（CUDA环境）
pip install -r requirements-gpu.txt
```

<!-- 第二章节：数学背景- 交代项目的数学/物理背景 - 并解释具体实现或使用了哪些公式 -->
<!-- 数学背景统一 2级 Header: ## -->
## 数学背景
地质学中常见的插值方法包括克里金插值法和空间反距离权重法（IDW）等。插值算法原理如下：

<!-- 如果是PINNS技术，要详细给出物理约束
物理约束统一3级 Header: ### -->
### 克里金插值法（Kriging）
核心思想：克里金插值法，也称空间自协方差最佳插值方法。克里金插值法考虑观测点与估计点之间的相对位置信息，利用观测点之间的空间位置信息对待求点进行无偏和最优估计。
目标点$x_0$处的插值：

$$
Z(x_0) = \sum_{i=1}^n \lambda_i Z(x_i)
$$

无偏性约束：

$$
\sum_{i=1}^n \lambda_i = 1
$$

变差函数：

$$
\gamma(h) = \frac{1}{2N(h)} \sum_{i=1}^{N(h)} [Z(x_i) - Z(x_i + h)]^2
$$

克里金系统方程：

$$
\begin{cases}
\sum_{j=1}^n \lambda_j \gamma(x_i, x_j) + \mu = \gamma(x_i, x_0), & i = 1, 2, ..., n \\
\sum_{j=1}^n \lambda_j = 1
\end{cases}
$$
### 反距离权重法（IDW）
核心思想：空间反距离权重法，也称为反距离加权法。该方法主要依赖于反距离的幂值，它的幂参数可以根据已知点和待插值点的距离来控制已知点对插值点的精度影响。该方法用周边采样点的值，估计未知点的值，以待插点与实际观测样本点之间的距离为权重，离插值点越近的样本点赋予的权重越大，其权重贡献与距离成反比。
目标点 $x$ 处的插值：

$$
Z(x) = \frac{\sum_{i=1}^n w_i Z_i}{\sum_{i=1}^n w_i}
$$

权重：

$$
w_i = \frac{1}{d_i^p}
$$
## 算法实现


#### 代码单元 2：克里金插值图生成

<!-- 
代码块用 
```python
...
包裹，上下空出一行
``` -->


```python
@st.cache_data  
def create_kriging_interpolated_map(df, element):  
    rbfi = Rbf(X[:, 0], X[:, 1], y, function='gaussian')  
    interpolated_values = rbfi(xx, yy)  
    # 类似IDW的地图渲染逻辑  
    return m  
```

#### 代码单元 3：IDW 插值图生成

<!-- 
代码块用 
```python
...
包裹，上下空出一行
``` -->


```python
@st.cache_data  
def create_idw_interpolated_map(df, element):  
    # 数据预处理与插值逻辑  
    element_data = df[['longitude', 'latitude', element]].dropna()  
    idw = KNeighborsRegressor(n_neighbors=4, weights='distance')  
    # 网格划分与预测  
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 100), np.linspace(y_min, y_max, 100))  
    interpolated_values = idw.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)  
    # 地图渲染  
    m = folium.Map(location=[lat_mean, lon_mean], zoom_start=10)  
    folium.raster_layers.ImageOverlay(...)  # 插值结果图层  
    folium.CircleMarker(...)  # 原始数据点标注  
    return m  
```
## 结果可视化

例如，我们现在已经有Cu元素的稀疏数据，可以通过插值得到以下分布：

| ![](https://www.science42.tech/cases/caseMarkdown/地质勘探中矿产元素异常分布模拟/viz/CU.jpg) |
|:--------------:|
| **Fig.2** Cu元素分布 |


- 使用 Folium 生成基础地图，定位至数据中心点，支持缩放（zoom_start=10）。 
- 叠加插值结果作为栅格图层（如 IDW 和克里金法的元素含量分布云图）。
- 标注原始数据点（CircleMarker），点击显示元素含量及百分比。
图窗还有交互功能：

|![pytorchES - Real and Imaginary](https://www.science42.tech/cases/caseMarkdown/地质勘探中矿产元素异常分布模拟/viz/jiao.png)|
|:--------------------:|
| **Fig.3** 交互  |

- 测距功能：通过 Folium 的MeasureControl插件实现两点距离测量。
- 定位功能：调用浏览器定位接口（LocateControl），显示用户当前位置。
- 图形绘制：支持绘制标记、多边形等。

实现该结果可视化的代码如下：
#### 代码单元 4：pytorchES结果可视化

```python
elif option == 'Generate Anomaly Map':
    df = pd.read_csv("Analytical_value_55K03.csv")
    st.title("Generate Anomaly Map 📊")
    # 用户输入元素名称
    search_bar = st.text_input("Enter the name of the element...", key="search_bar")
    element_name = st.session_state.search_bar
    if element_name:
        # 生成 IDW 地图
        st.subheader("IDW Interpolated Map")
        idw_map = create_idw_interpolated_map(df, element_name)
        folium_static(idw_map)
        # 生成克里金地图
        st.subheader("Kriging Interpolated Map")
        kriging_map = create_kriging_interpolated_map(df, element_name)
        folium_static(kriging_map)
```
---


## 主函数与数据加载

### 数据要求
输入文件：.csv格式，包含longitude（经度）、latitude（纬度）、元素名称列（如cu）。
例如：Analytical_value_55K03.csv
## 运行
### 代码单元 5：启动应用
```python
streamlit run main.py  
```
## 导航至生成异常图
输入元素名称（如cu），点击生成。
<!-- License章节 -->
## 贡献与许可证

恭喜您完成本项目的全部 Tutorial 学习！您可以使用本文提供的模块化代码在您自己的 Notebook 中运行各个代码单元，并根据实际需求调整参数或代码结构。

**贡献者：**  
- Junlin X.

**许可证：**  
本项目代码遵循 [GNU 通用公共许可证 第三版（GPLv3）](https://www.gnu.org/licenses/gpl-3.0.html)。您可以自由使用、修改和分发该代码，但需保留原始版权声明，并在分发时提供相同的许可证。

版权 © 硒钼科技（北京）。更多信息请访问 [Science42](https://www.science42.tech/#/index)。