Comparison of Euclidean Distance and Cosine Similarity Calculations Across Different Dimensional Scenarios.py代码通过实验对比了**欧氏距离**与**余弦相似度**在三种典型向量场景下的表现：低维稠密、高维稠密、高维稀疏。核心目的是观察**维度升高**和**向量稀疏性**对距离分布集中度（相对对比度）以及两种度量排序一致性的影响。

---

## 核心模块解析

### 1. 场景数据生成：`generate_scenario_data`

该函数使用可复现随机数生成器 `np.random.default_rng(seed)`，构造 `num_vectors` 条数据库向量 `database` 与 1 条查询向量 `query`：

* **`low_dim`（低维稠密，3 维）**：在 $[0, 1)^3$ 内生成 `float32` 均匀分布向量，几何空间紧凑，各点间直线距离差异较明显。
* **`high_dim_dense`（高维稠密，100 维）**：在 $[0, 1)^{100}$ 内生成 `float32` 均匀分布向量。维度增加后，随机向量趋向分布在超立方体角落与球壳附近，点对距离容易趋于集中。
* **`high_dim_sparse`（高维稀疏，100 维，约 10% 非零）**：通过布尔掩码 `mask_db` 与 `mask_q` 将约 90% 的分量置为 `0`，其余约 10% 保留 $[0, 1)$ 内的随机值，模拟 TF-IDF、词袋或高维特征稀疏表示。

---

### 2. 度量计算：`calculate_metrics`

该函数使用 `scipy.spatial.distance.cdist` 计算查询向量到全部数据库向量的度量结果，并处理边界情况：

* **欧氏距离**：调用 `cdist(query, database, metric="euclidean")` 并展平为一维数组，衡量两点间的直线距离（值越小越近）。
* **余弦距离转相似度**：先计算 `cosine` 距离（范围通常在 $[0, 2]$），通过 `np.nan_to_num(..., nan=1.0)` 防止全零向量导致 `0/0` 产生 `NaN`（零向量余弦距离设为 `1.0`，对应相似度 `0.0`），再通过 `1.0 - cosine_distances` 与 `np.clip(..., -1.0, 1.0)` 转换为余弦相似度（值越大越近）。

---

### 3. 统计汇总与对比：`summarize_comparison`

该函数输出分布统计量与排序相关性：

| 指标 | 计算方式 | 作用 |
| --- | --- | --- |
| **均值 / 标准差 / 范围** | `.mean()`、`.std()`、`.min()`、`.max()` | 反映距离或相似度的整体水平与离散程度 |
| **相对对比度** | `(euc.max() - euc.min()) / max(euc.min(), 1e-12)` | 衡量最远点与最近点欧氏距离的相对差距；高维下常出现距离集中，对比度下降 |
| **Spearman 排序相关** | `spearmanr(euc, -cos_sim).statistic` | 欧氏距离升序（越近越小）与负余弦相似度升序（越近越小）之间的秩相关系数，衡量两种度量排出的近邻顺序是否一致 |

---

## 运行结果
<img width="768" height="376" alt="3a336c06-fad9-43b4-8ef8-b670e5be9d51" src="https://github.com/user-attachments/assets/efc59a4f-aa9c-4ea8-ae71-3706076a8f8e" />

---
## 实验规律与潜在注意项

* **维度与稀疏性影响**：从 3 维稠密切换到 100 维稠密时，随机均匀分布下的欧氏距离整体增大且相对更集中；当加入 90% 稀疏性后，非零重叠维度减少，向量夹角与距离分布会进一步变化，欧氏距离与余弦相似度的排序一致性也会随之波动。
* **实现细节**：
1. `cdist` 输入为 `(1, dim)` 与 `(N, dim)`，输出 `(1, N)`，再通过 `.reshape(-1)` 转为长度 `N` 的一维数组。
2. 余弦相似度直接由 `1 - cosine_distance` 得到，未显式做 L2 归一化，对非零向量在浮点误差范围内等价于点积除以模长乘积；`np.clip` 可消除浮点舍入导致的 `1.0000001` 等越界值。
