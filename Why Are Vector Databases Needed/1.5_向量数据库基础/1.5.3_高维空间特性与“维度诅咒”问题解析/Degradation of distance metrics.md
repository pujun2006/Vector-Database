Degradation of distance metrics.py代码通过实验演示了高维空间中的维度灾难（Curse of Dimensionality）现象，具体观察随着特征维度 $d$ 从 `2` 增加到 `100` 时，欧氏距离（Euclidean Distance）**与**余弦相似度（Cosine Similarity）的统计分布变化。

---

### 一、 代码逐段详细说明

1. **后端与中文字体配置**
```python
import matplotlib
matplotlib.use('TkAgg')
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

```


* `matplotlib.use('TkAgg')` 指定使用 Tk 交互式窗口渲染图形（适合本地桌面脚本运行；若在无 GUI 的服务器或 Jupyter 中运行，有时需改用 `Agg` 或默认后端）。
* `font.sans-serif` 与 `axes.unicode_minus` 分别用于避免中文乱码和负号显示异常。


2. **随机种子与高维均匀分布采样**
```python
np.random.seed(42)
def generate_high_dim_data(dimensions, num_points=500):
    return np.random.rand(num_points, dimensions)

```


* 固定随机种子 `42` 保证实验可复现。
* 在 $[0, 1)^d$ 的超立方体中独立均匀采样 `500` 个点，每个维度相互独立且取值范围相同。


3. **成对距离与相似度提取**
```python
eu_distances = euclidean_distances(data)
cos_similarities = cosine_similarity(data)
eu_dist_flat = eu_distances[np.triu_indices(num_points, k=1)]
cos_sim_flat = cos_similarities[np.triu_indices(num_points, k=1)]

```


* `euclidean_distances` 和 `cosine_similarity` 都会输出形状为 `(500, 500)` 的方阵。
* `np.triu_indices(num_points, k=1)` 提取**严格上三角**（不包含对角线自身到自身的 `0` 距离或 `1` 相似度，也不重复计算对称点对），共 $\binom{500}{2} = 124,750$ 对点。


4. **统计指标计算**
* **欧氏距离均值（`euclidean_mean`）** 与 **标准差（`euclidean_std`）**：衡量点对之间绝对距离的中心位置与波动幅度。
* **变异系数（`euclidean_cv` = $\sigma / \mu$）**：消除绝对尺度随维度增长的影响，衡量**相对离散程度**。
* **余弦相似度均值与标准差**：衡量向量夹角余弦 $\cos\theta = \frac{\mathbf{u}\cdot\mathbf{v}}{\Vert{}\mathbf{u}\Vert{}\Vert{}\mathbf{v}\Vert{}}$ 的集中趋势与离散程度。


5. **控制台打印与双子图可视化**
* 终端逐维度打印统计摘要；随后绘制左右两个子图：左图展示欧氏距离均值与变异系数（CV）随维度的变化，右图展示余弦相似度均值与标准差随维度的变化。

<img width="1475" height="575" alt="80e105d1-e883-414c-bc0c-170085e390af" src="https://github.com/user-attachments/assets/62f4fb39-712c-4c6f-9f2d-e99d73df16d6" />
<img width="781" height="145" alt="6eee8e7e-f734-4b30-9794-7b645493c6d4" src="https://github.com/user-attachments/assets/7f1cabe2-2591-4221-bce1-9fba0127c8ee" />



---

### 二、 什么是“距离度量的退化”（Distance Concentration）？

在低维空间中，样本点之间往往存在明显的“近邻”与“远邻”差异；但在高维空间中，随着维度 $d$ 增大，**任意两点之间的距离或相似度趋于集中**，导致“最近邻”与“最远邻”之间的相对差距急剧缩小。这种现象称为**距离集中（Distance Concentration）**，也是距离度量在高维下发生**退化**的核心表现。

#### 1. 欧氏距离的退化机制

设每个维度上的坐标差独立同分布，方差为 $\sigma_1^2$，期望平方差为 $m_2$。在 $d$ 维空间中，欧氏距离平方为：


$$D_d^2 = \sum_{i=1}^{d} (x_i - y_i)^2$$

* **绝对尺度随 $\sqrt{d}$ 增长**：每个维度都贡献非负的距离平方项，因此欧氏距离均值大致按 $\sqrt{d}$ 上升（在 $[0,1)^d$ 均匀分布下，单维坐标差的均方值为 $\frac{1}{6}$，故 $d$ 维欧氏距离均值约为 $\sqrt{d/6}$）。
* **相对对比度（CV）下降**：当各维度独立噪声或随机波动叠加时，方差随 $d$ 线性增长，而均值按 $\sqrt{d}$ 增长，使得变异系数 $\text{CV} = \frac{\text{std}}{\text{mean}}$ 趋向于 $0$（在独立同分布条件下约为 $\frac{\text{const}}{\sqrt{d}}$）。
* **后果**：点与点之间“都很远”，且“远近差不多”，最近邻与最远邻的相对差异变弱，基于距离的聚类、KNN 或异常检测容易失去区分度。

#### 2. 余弦相似度的退化机制

在高维空间中，两个随机向量的点积由 $d$ 个分量求和组成，而模长按 $\sqrt{d}$ 增长：

* **向正交方向集中**：对于零均值各向同性分布，随机高维向量几乎相互正交，余弦相似度集中在 $0$ 附近，且标准差随维度升高而缩小（量级约为 $O(1/\sqrt{d})$）。
* **本代码中的特殊现象（$[0,1)^d$ 均匀分布）**：由于采样落在**第一卦限（非负坐标）**，向量夹角不会像零均值对称分布那样围绕 $0$ 波动，而是随着维度增加，各分量均值趋近 $0.5$、方差相对变小，向量方向逐渐靠近对角线方向 $(1, 1, \dots, 1)$，因此余弦相似度均值会向一个正值收敛，同时标准差同样逐步缩小。
* **后果**：所有样本对的余弦相似度挤在很窄的区间内，细微的方向差异容易被淹没。

---

### 三、 实践中的关键补充与应对思路

* **“高维”不等于“必然完全失效”**：真实数据通常不是均匀铺满整个超立方体，而是集中在低维流形（Manifold）或稀疏子空间上；此外，当信号集中在少数关键维度而其余维度为纯噪声时，距离退化会更明显。
* **常见缓解方法**：
1. **降维与特征选择**：如 PCA、SVD、自编码器或剔除无关噪声维度。
2. **度量与表示调整**：结合任务选择更合适的相似度/核函数，或使用预训练表征与度量学习（Metric Learning）拉近同类、推开异类。
3. **高维近似检索**：在向量检索场景中，常配合归一化、乘积量化（PQ）或图索引（如 HNSW）在精度与效率之间做权衡。
