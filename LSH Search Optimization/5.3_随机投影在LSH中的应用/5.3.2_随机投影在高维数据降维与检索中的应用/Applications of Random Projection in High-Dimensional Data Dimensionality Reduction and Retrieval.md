Applications of Random Projection in High-Dimensional Data Dimensionality Reduction and Retrieval.py代码构建了一个**面向高维最近邻检索的随机投影评估与两阶段检索原型**：以原始高维欧氏距离的 Top-$k$ 作为真值基准，对比**低维直接检索**与**低维初筛 + 高维精排**在多个降维维度下的 `Recall@k` 表现，并输出单个查询点的具体近邻结果。

---

## 一、 核心评估函数 `evaluate_recall_at_k`

该函数负责把“降维后的近邻候选”映射回“原始高维真值”，计算两种检索策略的召回率：

```python
gt_nn = NearestNeighbors(n_neighbors=k, metric="euclidean").fit(db_high)
_, gt_indices = gt_nn.kneighbors(queries_high)

low_nn = NearestNeighbors(n_neighbors=candidate_pool, metric="euclidean").fit(db_low)
_, cand_indices = low_nn.kneighbors(queries_low)

```

* **真值构造（Ground Truth）**：在 `db_high` 上拟合欧氏距离最近邻模型，获取每个查询点在高维空间中真实最近的 `k` 个样本索引 `gt_indices`。
* **低维候选召回**：在 `db_low` 上检索每个查询点最近的 `candidate_pool` 个候选索引 `cand_indices`。边界保护 `min(max(candidate_pool, k), n_db)` 确保候选池不小于 `k` 且不超过数据库总量 `n_db`。
* **两种召回率统计**：
1. **低维直接 `Recall@k**`：直接取 `cand_indices[q_idx, :k]` 与 `gt_set` 的交集大小除以 `k`。
2. **初筛 + 精排 `Recall@k**`：取出全部 `candidate_pool` 个低维候选，用它们对应的**原始高维向量** `db_high[cands]` 重新计算到 `queries_high[q_idx]` 的精确欧氏距离并排序，取前 `k` 个与 `gt_set` 计算交集比例。



---

## 二、 `main()` 实验流程拆解

| 阶段 | 关键逻辑 | 观察目的 |
| --- | --- | --- |
| **1. 数据与 JL 参考界** | 生成 `2000` 条 `200` 维库向量与 `100` 条查询向量；调用 `johnson_lindenstrauss_min_dim(n_samples=2000, eps=0.2)` 计算理论维度下界 | 建立统一的基准数据集与多查询评估集，消除单点偶然性；给出 JL 理论界作维度参考 |
| **2. 多维度召回率扫描** | 遍历 `k_dim` 为 `[16, 32, 64, 128]`，每次用 `GaussianRandomProjection` 在 `db_high` 上 `fit_transform`，再对 `queries_high` 做 `transform` | 观察随降维维度增大，低维直接检索与“初筛 50 + 高维精排”的 `Recall@5` 变化及差距 |
| **3. 单查询细节打印** | 固定 `demo_k = 64`，打印第一个查询点在高维与低维空间中各自 Top-5 近邻的索引与距离 | 直观对照索引重叠情况，以及低维距离与高维距离的数值差异 |

---

## 三、 运行结果
<img width="1045" height="339" alt="4524a1d6-1dd1-4bee-91f0-5a34e225176d" src="https://github.com/user-attachments/assets/78371558-88ca-408e-9e47-5c0cf76aa45d" />

---
## 四、 关键工程细节与潜在改进点

1. **真值 `gt_nn` 放在循环外更高效**
当前 `evaluate_recall_at_k` 在每次循环中都会重新拟合一次 `gt_nn`（`db_high` 在整个 `main()` 中并未改变）。将 `gt_indices` 提前算好传入函数，可避免重复计算高维真值。
2. **数据分布与高维距离集中**
`rng.random((num_points, high_dim))` 生成的是各维独立 $[0, 1)$ 均匀分布向量。在高维空间中，独立均匀分布点对的距离相对差异较小，边界近邻更容易受投影扰动影响；若换成带聚类结构或归一化向量数据，召回率曲线会呈现不同的形态。
3. **两阶段检索中的“精排”与“索引”分工**
代码中 `NearestNeighbors` 内部使用暴力或树/球树检索，实际大规模向量检索系统中，低维投影常用于缩小候选集或配合索引结构，而高维向量精排则用于修正近邻排序误差；同时需评估随 `k_dim` 和 `candidate_pool` 增大带来的额外计算开销。
