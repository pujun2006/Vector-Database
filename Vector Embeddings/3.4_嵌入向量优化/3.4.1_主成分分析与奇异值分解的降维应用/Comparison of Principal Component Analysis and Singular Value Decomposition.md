Comparison of Principal Component Analysis and Singular Value Decomposition.py代码从**中心化机制、重构误差、维度曲线、稀疏矩阵适配**以及**降维后的 Top-K 近邻召回率**五个维度对比 `PCA` 与 `TruncatedSVD`。

---

### 一、 数据生成与指标计算函数

| 函数名 | 作用与逻辑 | 关键细节 |
| --- | --- | --- |
| `generate_clustered_vectors` | 生成带聚类结构与全局均值偏移的稠密矩阵 | 采样 `num_clusters` 个簇中心（均值 `mean_shift=5.0`），按 `labels` 分配后叠加高斯噪声，输出 `float32` 数组；便于体现 `PCA` 减均值与 `TruncatedSVD` 不减均值的差异。 |
| `generate_sparse_matrix` | 生成稀疏 `csr_matrix` 特征矩阵 | 使用 `scipy.sparse.random(..., format="csr")` 按 `density` 生成稀疏矩阵，模拟词袋或 TF-IDF 特征。 |
| `calc_recall_at_k` | 计算降维前后 Top-K 近邻重叠比例 | 对每条查询对比预测前 `top_k` 索引与 Ground Truth 前 `top_k` 集合的交集大小除以 `top_k`，再求均值。 |

---

### 二、 三组核心评估函数

1. **`evaluate_dense_comparison`（单维度综合对比）**
* 对同一份稠密数据分别拟合 `PCA(n_components)` 与 `TruncatedSVD(n_components)`，计时并计算逆变换后的重构均方误差（MSE）。
* 以原始高维空间的前 `100` 条样本作为查询，取欧氏距离最近的 `1` 到 `top_k` 个邻居（切片 `[:, 1 : top_k + 1]` 跳过自身）作为 Ground Truth，再评估降维后空间中的 `Top-10` 召回率。
* 输出累计解释方差比、重构 MSE、降维后向量平均 L2 范数、Top-10 召回率与耗时。


2. **`evaluate_dimension_curve`（多维度变化趋势）**
* 遍历 `dims`（默认 `[2, 5, 10, 20, 30]`），逐一记录 `PCA` 与 `TruncatedSVD` 在不同目标维度 $k$ 下的累计解释方差比和重构 MSE，观察信息保留与误差收敛速度。


3. **`evaluate_sparse_input`（稀疏矩阵输入对照）**
* 直接向 `TruncatedSVD` 传入 `csr_matrix`，保持稀疏结构；对 `PCA` 则先调用 `.toarray()` 转为稠密矩阵再拟合，体现两者在稀疏输入上的处理路径差异。



---

### 三、 运行结果
<img width="838" height="571" alt="f0cf7564-27ca-48d5-8fe0-7e8a223e7baa" src="https://github.com/user-attachments/assets/c1b2c740-eb66-46a9-baa0-1a52f330000c" />

---
### 四、 可进一步注意的小细节

* **“方差比”统计口径的细微差别**：对 `TruncatedSVD` 而言，当输入存在非零均值偏移时，其在未中心化矩阵上计算的奇异值与中心化后的方差结构不同，看**重构 MSE** 和 **下游召回率** 往往比单独看解释方差比更直观。
* **检索评估样本来源**：当前用 `data[:num_queries]` 自查（库内样本查库内其他样本）；若用于独立查询集，可将查询集单独传入并去掉 `[:, 1 : top_k + 1]` 中的起始偏移 `1`。
