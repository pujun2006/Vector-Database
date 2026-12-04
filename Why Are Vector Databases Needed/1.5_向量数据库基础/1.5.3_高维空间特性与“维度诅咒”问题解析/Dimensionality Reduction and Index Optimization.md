Dimensionality Reduction and Index Optimization.py代码演示了一个典型的**高维向量降维与近似最近邻（ANN）检索实验**流程：先用 **PCA** 将 100 维随机数据压缩到 10 维，再用 **Faiss HNSW** 做近似欧氏距离检索并与 **精确近邻（Exact NN）** 对比召回率（Recall@k）和耗时，最后比较降维前后 **余弦相似度** Top-k 的重合度。

---

### 核心流程拆解

1. **数据生成与评估函数**
* `generate_data`：使用 `np.random.default_rng(seed)` 生成 `(1000, 100)` 的 `[0, 1)` 均匀分布随机矩阵，保证实验可复现。
* `recall_at_k`：计算近似/降维后结果集合与基准集合在 Top-k 内的交集占比（`len(exact_set & approx_set) / len(exact_neighbors)`）。


2. **PCA 降维（100 维 → 10 维）**
* `PCA(n_components=10)` 拟合原始数据并投影到前 10 个主成分空间。
* 对均匀随机高维数据而言，各方向方差接近，因此前 10 维的累计方差解释率通常只有 ~10% 左右（真实语义/特征数据通常会高得多）。
* `np.ascontiguousarray(..., dtype=np.float32)` 将内存布局转为 C 连续的 `float32`，这是 Faiss C++ 后端的标准输入要求。


3. **精确欧氏近邻基线（`NearestNeighbors`）**
* 在降维后的 10 维空间中用 `metric="euclidean"` 检索 `k + 1` 个最近邻，并过滤掉 `query_index`（自身，距离为 0），保留前 `k` 个结果作为精确基准。
* 注意：`t0` 到 `exact_time_ms` 包含了 `fit` 建树/计算和 `kneighbors` 查询的总时间，而 Faiss 部分只计时 `search` 阶段。


4. **Faiss HNSW 近似检索（`IndexHNSWFlat`）**
* `faiss.IndexHNSWFlat(reduced_dim, 16, faiss.METRIC_L2)` 构建分层可导航小世界图（HNSW），每个节点基础连接度 `M = 16`，距离度量为平方欧氏距离（L2）。
* `efConstruction = 200` 控制建图时的候选集宽度（越高建图越慢、图质量越好）；`efSearch = 50` 控制查询时的搜索宽度（越高召回率越高、查询越慢）。
* Faiss `METRIC_L2` 返回的是**平方距离** $d^2$，代码中通过 `np.sqrt(max(dist, 0.0))` 还原为标准欧氏距离，并用 `lbl != -1` 防御无效索引。


5. **降维前后余弦相似度对比**
* 分别在 100 维原始数据和 10 维 PCA 数据上计算查询点与全量点的 `cosine_similarity`，按降序排序并排除自身后取 Top-5，计算交集重合度。
* **原理细节**：PCA 是线性正交变换，能较好保留**欧氏距离**结构，但 PCA 中心化会平移原点，且截断主成分会改变向量夹角，因此降维后余弦相似度 Top-k 往往会有明显偏移。



---
### 运行结果
<img width="750" height="384" alt="63cce107-1b47-475b-9c24-fbf2d3847cc8" src="https://github.com/user-attachments/assets/a26506eb-25ee-4518-bf77-41ea37792b22" />

---
### 关键细节与潜在改进点

| 维度 | 当前写法 | 潜在问题 / 改进建议 |
| --- | --- | --- |
| **计时口径** | 精确近邻统计 `fit + kneighbors`，Faiss 只统计 `search` | 若要公平对比查询延迟，应将 `exact_nn.fit(...)` 放在 `t0` 计时之前；若要对比全流程，则需把 `faiss_hnsw.add(...)` 计入。 |
| **PCA 与余弦相似度** | 直接对 PCA 后的向量算余弦相似度 | 余弦相似度关注方向夹角，高维文本/Embedding 场景通常先做 L2 归一化再算内积（`IndexFlatIP` / `IndexHNSWFlat` 配合归一化）。 |
| **数据分布** | 纯随机均匀分布 | 随机数据在 100 维下存在“维度灾难”（点间距离趋同），实际业务建议用带簇结构的合成数据或真实 Embedding 测试。 |
