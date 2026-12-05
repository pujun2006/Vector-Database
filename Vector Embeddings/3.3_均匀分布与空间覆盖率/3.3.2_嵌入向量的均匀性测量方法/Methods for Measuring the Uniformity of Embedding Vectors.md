Methods for Measuring the Uniformity of Embedding Vectors.py代码用于**评估高维向量空间（或嵌入向量 Embedding）的分布均匀性与几何特性**，涵盖欧氏距离集中效应、单位超球面均匀性（对比学习常用指标）以及奇异值谱有效维度。

---

### 一、 核心功能与模块结构

代码由 6 个函数组成，按“生成/预处理 → 指标计算 → 综合评估与输出”组织：

1. **`generate_high_dim_vectors`**：使用现代随机数生成器 `np.random.default_rng(seed)` 生成形状为 `[N, D]`、在 `[0, 1)` 上均匀分布的浮点向量，保证结果可复现。
2. **`l2_normalize_vectors`**：将每个向量除以各自的 L2 范数投影到单位超球面上，并用 `eps` 做下界裁剪，防止零向量除零。
3. **`_upper_triangle_values`**：提取方阵严格上三角（`i < j`）元素，避免把对角线自身距离（`0`）和对称重复对（`(i, j)` 与 `(j, i)`）混入统计。
4. **`compute_gaussian_uniformity`**：计算单位球面上基于高斯核对数势能的均匀性指标（Wang & Isola 对比学习 Uniformity 指标的常见形式）：

$$\mathcal{L}_{\text{uniform}}(t) = \log \left( \frac{1}{\vert{}\{(i,j): i < j\}\vert{}} \sum_{i < j} \exp\left(-t \Vert{}z_i - z_j\Vert{}_2^2\right) \right)$$



其中 $z_i$ 为单位向量。值越低（越负），说明点对之间的平均排斥势越弱、分布越分散均匀。

5. **`compute_effective_rank`**：先对向量按列中心化（减去各维度均值），做奇异值分解（SVD）得到奇异值 $\sigma_k$，归一化为概率分布 $p_k = \sigma_k / \sum_j \sigma_j$，再通过香农熵计算有效维度：

$$\text{Effective Rank} = \exp\left( -\sum_k p_k \ln p_k \right)$$



用于判断信息是集中在少数主方向，还是均匀分布在多个正交方向。

6. **`evaluate_embedding_uniformity` 与 `main`**：整合上述指标，打印格式化摘要并返回包含中间数组与标量的字典。

---

### 二、 评估指标速查

| 指标 | 计算逻辑 | 物理/几何含义 |
| --- | --- | --- |
| **最近邻距离均值 / 方差** | 每个点到其他点最小欧氏距离的均值与方差 | 反映局部邻域疏密程度与波动 |
| **距离分布变异系数** | 严格上三角成对欧氏距离的 `std / mean` | 高维空间中成对距离常趋于集中，变异系数往往较小 |
| **空间覆盖率** | 严格上三角距离小于 `mean_nearest_distance * coverage_multiplier` 的比例 | 衡量局部邻域阈值内的成对连接/覆盖密度 |
| **原始 L2 范数均值 / 标准差** | 归一化前各向量的模长统计 | 观察向量幅值是否差异悬殊 |
| **成对余弦相似度均值 / 标准差** | 单位向量内积（裁剪至 `[-1, 1]`）严格上三角统计 | 衡量方向夹角整体偏正交、同向还是反向 |
| **单位向量均值模长** | `||mean(unit_vectors)||_2` | 越接近 `0` 越说明方向分布越各向同性、无明显单向漂移 |
| **高斯核对数势能均匀性** | 见上文公式，默认 `t = 2.0` | 越低表示单位球面覆盖越均匀，坍缩到局部簇的风险越低 |
| **有效维度（Effective Rank）** | 奇异值熵的指数，并与原始维度 `D` 对比 | 接近 `D` 表示各方向方差均衡；远小于 `D` 表示存在低秩坍缩或强相关性 |

---

### 三、 运行结果
<img width="700" height="273" alt="94f8e441-213f-4b62-a817-d40ad8e17295" src="https://github.com/user-attachments/assets/d4a6f811-1ac7-4097-affc-fcb86e784f5f" />

---
### 四、 实现细节与潜在注意点

* **数值稳定性**：在 `l2_normalize_vectors` 中，`norms` 已做 `safe_norms` 裁剪，但打印的 `np.mean(norms)` 使用的是原始 `norms`；在 `compute_gaussian_uniformity` 中，`np.log(np.clip(..., 1e-12, None))` 避免 `mean(potentials)` 极小时出现 `-inf`。
* **计算复杂度**：`cdist` 和 `np.linalg.svd` 对稠密矩阵均为 $O(N^2 D)$ 或 $\min(N^2 D, N D^2)$ 级别开销。当样本量 `N` 很大（例如数万以上）时，成对距离矩阵会占用较大内存，实际工程中常需分批计算或抽样估计。
* **分布假设差异**：`main` 默认使用的是 `[0, 1)` 均匀分布（非零均值、非球面分布）；若直接传入神经网络的 Embedding，建议对比归一化前后的**有效维度**与**高斯均匀性**，以区分“方向坍缩”和“范数/偏移主导”。
