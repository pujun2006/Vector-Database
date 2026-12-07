Application of Random Projection in Dimensionality Reduction and Retrieval for User Profiling.py代码实现了一个**面向用户画像降维与相似用户检索的实验原型**，核心目标是验证在模拟稀疏、异构、带群体结构的用户画像特征上，使用**随机投影（Random Projection, RP）**压缩维度后，对相似用户召回率（`Recall@K`）的影响，以及**低维初筛 + 高维精排**两阶段检索的作用。

---

## 一、 核心辅助函数解析

### 1. `generate_mock_user_profiles`：模拟用户画像特征

该函数构造贴近真实用户画像特点的合成数据：

* **潜在群体结构**：先生成 `num_clusters` 个簇中心（`cluster_centers`），为每位用户分配簇归属并叠加高斯噪声，模拟兴趣相似的人群聚集。
* **特征稀疏性**：通过 `sparsity_mask_prob = 0.7` 生成掩码 `zero_mask`，将约 70% 的位置置为 `0.0`，模拟用户标签未激活或行为特征稀疏缺失。
* **非负与量纲差异**：使用 `np.clip(..., a_min=0.0, a_max=None)` 约束非负偏好/频次特征，并将前 `dim // 5` 个维度的数值放大 `10.0` 倍，模拟不同特征维度之间量纲或权重悬殊的情况。

### 2. `evaluate_user_retrieval`：评估两阶段检索的 `Recall@K`

该函数以**原始高维空间（`db_high`）的精确欧氏距离 Top-`top_k**` 作为真值（Ground Truth），对比两种检索策略的平均召回率：

* **真值计算**：用 `NearestNeighbors(n_neighbors=top_k, metric="euclidean")` 在 `db_high` 上拟合，得到每个查询用户的真实最相似 `top_k` 用户索引 `gt_indices`。
* **低维候选检索**：在投影后的低维空间（`db_low`）检索每个查询用户最近的 `candidate_m` 个候选用户 `cand_indices`。
* **直接检索 `Recall@K**`：直接取低维结果的前 `top_k` 个（`cand_indices[q_idx, :top_k]`），计算与 `gt_set` 的交集比例。
* **初筛 + 高维精排 `Recall@K**`：从低维召回的 `candidate_m` 个候选中，取出它们对应的**原始高维画像向量** `db_high[cands]`，重新计算与 `queries_high[q_idx]` 的精确欧氏距离并排序，取前 `top_k` 个再与 `gt_set` 计算交集比例。

---

## 二、 `main()` 执行流程拆解

| 步骤 | 关键操作 | 作用与观察点 |
| --- | --- | --- |
| **1. 生成画像库与目标用户** | 生成 `5000` 名库用户与 `100` 名目标用户（均为 `300` 维） | 建立多查询测试集，避免单用户抽样带来的结果偶然性 |
| **2. 特征标准化** | `StandardScaler` 仅在 `raw_profiles` 上 `fit`，再对 `raw_profiles` 与 `raw_targets` 调用 `transform` | 消除前 20% 维度放大 `10` 倍带来的量纲主导效应，并防止查询集泄漏到缩放统计量中 |
| **3. 参考 JL 维度界** | 调用 `johnson_lindenstrauss_min_dim(n_samples=5000, eps=0.2)` | 给出在样本量与误差容限 $\epsilon=0.2$ 下的理论最小维度参考值 |
| **4. 高斯投影多维度扫描** | 遍历 `k_dim` 为 `[24, 48, 96, 160]`，拟合 `GaussianRandomProjection` 并评估召回率 | 观察随降维维度增大，低维直接检索与“初筛 60 + 高维精排”召回率的提升及精排带来的增益 |
| **5. 稀疏投影对比** | 在 `sparse_k = 96` 下运行 `SparseRandomProjection` 并评估召回率 | 对比稀疏随机矩阵在相同维度下的检索表现，体现高维稀疏特征场景的适配思路 |
| **6. 单用户近邻明细展示** | 针对 `targets_scaled[:1]`（目标用户 0），打印 `k=96` 下的高维精确 Top-5 与低维投影 Top-5（用户 ID 与距离） | 直观查看近邻 ID 命中情况以及低维距离与高维距离的差异 |

---

## 三、 运行结果
<img width="1181" height="356" alt="e1e7d048-2da6-465d-8883-22a6081ef865" src="https://github.com/user-attachments/assets/f290b868-3d2f-4ecd-b257-38e983cd2a35" />

---
## 四、 工程实践要点与可改进细节

1. **避免循环内重复构建真值索引**
`evaluate_user_retrieval` 在每次 `for` 循环中都会重新拟合 `gt_nn`；由于整个 `main()` 中 `db_high` 和 `queries_high` 保持不变，提前计算一次 `gt_indices` 传入函数可减少重复计算开销。
2. **精排阶段的向量来源**
两阶段检索之所以能提升 `Recall@K`，是因为低维投影距离存在近似扰动，扩大候选池（`candidate_m = 60`）能提高真实近邻被纳入初筛集合的概率，随后再用原始高维向量精确排序修正名次；实际系统中需权衡 `candidate_m` 增大带来的精排计算成本。
3. **投影器拟合与查询一致性**
`GaussianRandomProjection` 和 `SparseRandomProjection` 必须在库向量上拟合后，对目标/查询用户调用 `transform` 复用同一投影矩阵与缩放参数，确保库向量与查询向量处于同一投影坐标空间。
