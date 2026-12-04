The sparsity characteristic of data.py代码是一套用于演示**维度灾难**（Curse of Dimensionality）下**距离分布集中化**与**局部空间稀疏性**的数值实验脚本。它通过在 $[0, 1]^d$ 超立方体中均匀采样随机点，观察维度 $d$ 从 2 增长到 100 时，点对距离尺度、距离相对差异以及固定半径邻域密度的变化规律。

---

### 一、 核心实验逻辑与数学背景

当数据在 $[0, 1]^d$ 中独立均匀分布时，每个维度上的分量 $X_k \sim \text{Uniform}(0, 1)$，均值为 $0.5$，方差为 $1/12$：

1. **距离尺度随 $\sqrt{d}$ 增长**：两个独立采样点的欧氏距离平方为 $\sum_{k=1}^d (X_k - Y_k)^2$，其期望随维度 $d$ 线性增长，因此欧氏距离本身大致按 $\sqrt{d}$ 量级放大。
2. **距离集中趋势**：在高维空间中，任意两点间的距离趋于接近（即“远近不分”）。代码中用**变异系数**（CV = std / mean）和**相对极差**（d_max - d_min) / d_min）来刻画这种相对离散程度的收敛或变化。
3. **局部邻域稀疏性**：固定半径 $r = 0.8$ 的超球体体积在超立方体中的占比会随维度升高急剧萎缩，导致固定半径内的平均邻居数迅速下降甚至归零。

---

### 二、 逐函数与模块说明

#### 1. 后端与随机种子设置

* `matplotlib.use('TkAgg')`：指定基于 Tkinter 的交互式图形后端，配合 `plt.show()` 可弹出窗口查看图像（若系统无 Tkinter 支持，可改用其他 GUI 后端或保存为图片文件）。
* `np.random.seed(42)`：固定 NumPy 全局随机种子，保证每次运行生成的随机坐标和统计结果完全一致。

#### 2. `generate_data(dimensions, num_points=1000)`

* 调用 `np.random.rand(num_points, dimensions)` 生成形状为 `(num_points, dimensions)` 的二维数组，每个元素落在 $[0, 1)$ 区间内，模拟 $d$ 维单位超立方体中的均匀样本。

#### 3. `calculate_pairwise_distances(data)`

* 使用 `sklearn.metrics.pairwise.euclidean_distances(data, data)` 计算全部 `num_points × num_points` 的两两欧氏距离矩阵。
* 通过 `np.triu_indices(data.shape[0], k=1)` 提取严格上三角（`k=1` 跳过主对角线），避免将“点与自身的距离 0”和“重复对称距离 $(i, j)$ 与 $(j, i)$”混入统计。

#### 4. `analyze_sparsity_and_distribution(dimensions_list, num_points=1000, neighbor_radius=0.8)`

遍历 `dimensions_list` 中的每个维度并计算五项核心指标：

| 指标名称 | 代码计算方式 | 观察目的 |
| --- | --- | --- |
| **平均距离 (`mean_dist`)** | `np.mean(pairwise_dists)` | 反映点对距离的整体尺度随维度上升的趋势 |
| **标准差 (`std_dist`)** | `np.std(pairwise_dists)` | 绝对距离波动大小 |
| **变异系数 (`cv_dist`)** | `std_dist / mean_dist` | 剔除尺度放大影响后的相对离散度 |
| **相对极差 (`rel_range`)** | `(max_dist - min_dist) / min_dist` | 最远点对与最近点对距离差相对最小距离的比例 |
| **平均邻居数 (`avg_neighbors`)** | 统计满足 `0 < dist <= neighbor_radius` 的点数均值 | 直接衡量固定半径超球体内的局部样本密度 |

#### 5. 可视化函数

* **`plot_sparsity_metrics`**：生成 `2 × 2` 子图，依次展示平均距离、变异系数、相对极差以及半径 `r = 0.8` 内平均邻居数随维度的变化曲线。
* **`plot_2d_comparison`**：在二维空间（`dim = 2`）生成 200 个点，以 `(0.5, 0.5)` 为圆心、半径 `0.5`（对应 `(x - 0.5)^2 + (y - 0.5)^2 <= 0.25`）划分圆内点与角落区域点，并设置 `set_aspect("equal")` 保持横纵轴等比例，直观展示圆内与四角区域的分布关系。

#### 6. 主程序入口 (`if __name__ == "__main__":`)

* 依次测试维度 `[2, 5, 10, 50, 100]`（每维 1000 个样本，邻域半径 `0.8`），先打印终端汇总表，再依次弹出两张统计与二维对比图。

#### 7. 运行结果
<img width="1479" height="975" alt="755ea633-08ad-488d-98a6-154545283453" src="https://github.com/user-attachments/assets/eb3eadb5-67e8-4ead-a983-67ba2873e516" />
<img width="1154" height="134" alt="12c47f61-0223-42a3-b968-6710d265f9fd" src="https://github.com/user-attachments/assets/00498071-b2f9-48cb-97e4-e367d9661485" />
<img width="698" height="710" alt="8ec0fd35-f296-4a58-957b-9d806bcb84d4" src="https://github.com/user-attachments/assets/5eaa3f4e-cecb-4906-8b8d-f6aec12391b6" />


---

### 三、 可留意的代码细节与优化点

* **重复计算距离矩阵**：`calculate_pairwise_distances` 函数在 `analyze_sparsity_and_distribution` 中未被直接调用，而是直接在循环内计算了 `dist_matrix`；若后续复用，可直接调用该函数减少冗余逻辑。
* **大样本内存与算力开销**：`euclidean_distances(data, data)` 的时间与空间复杂度均为 $O(N^2 \cdot d)$。当 `num_points` 增大到数万时，完整距离矩阵会占用较多内存，可改用分块计算或 `scipy.spatial.cKDTree` / `NearestNeighbors` 统计邻域。
* **绘图窗口阻塞顺序**：当前两个 `plt.show()` 为默认阻塞模式，关闭第一张 `2 × 2` 图表窗口后，才会弹出第二张二维散点图。
