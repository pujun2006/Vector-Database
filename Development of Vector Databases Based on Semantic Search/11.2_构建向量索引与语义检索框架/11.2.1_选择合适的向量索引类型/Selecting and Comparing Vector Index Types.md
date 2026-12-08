Selecting and Comparing Vector Index Types.py代码构建了一个**面向 FAISS 向量索引的基准评测脚本**，用于对比 `Flat`、`IVF`（`IndexIVFFlat`）和 `HNSW`（`IndexHNSWFlat`）三种索引在**建库耗时**、**单次查询延迟**以及**相对于精确检索的 `Recall@K**` 上的表现。

---

### 1. 模拟数据与评测指标（`generate_clustered_data`、`compute_recall_at_k`）

* **`generate_clustered_data`**：生成 `num_clusters` 个簇中心，再为每条向量叠加高斯噪声，形成带有聚类结构的 `float32` 数组。相比纯均匀随机向量，这种分布更接近语义向量在空间中的聚集特征，便于观察倒排聚类与图索引的行为。
* **`compute_recall_at_k`**：以精确检索返回的 `ground_truth` Top-K 为基准，计算近似索引返回的 `predicted` Top-K 与真值集合的交集比例均值，用来量化近似搜索牺牲了多少准确率。

---

### 2. 索引构建与检索执行（`build_index`、`search_index`）

* **`build_index`**：使用 `time.perf_counter()` 记录建索引耗时，并按索引类型初始化：
* **`Flat`**：`faiss.IndexFlatL2(dim)` 直接保存原始向量，无需训练，检索时暴力计算欧氏距离（L2），结果精确但随数据量线性变慢。
* **`IVF`**：先用 `IndexFlatL2` 作为量化器构建 `IndexIVFFlat`，调用 `train(data)` 训练聚类中心（`n_list` 个桶），再调用 `add(data)` 将向量归入对应倒排列表。
* **`HNSW`**：构建 `IndexHNSWFlat(dim, hnsw_m, faiss.METRIC_L2)` 分层图索引，配置 `efConstruction` 控制构图时的候选集宽度与建图质量。


* **`search_index`**：
* 根据索引类型动态设置查询阶段参数：`nprobe`（IVF 检索时探测的聚类桶数量）与 `efSearch`（HNSW 搜索时的动态候选队列大小）。
* 先用前几条查询做一次预热，再计时执行 `index.search(queries, k)`，最后折算为**平均单次查询耗时（毫秒）**。



---

### 3. 对比评测与选型输出（`evaluate_indexes`、`print_selection_guide`、`main`）

* **`evaluate_indexes`**：先跑一次 `Flat` 拿到精确最近邻真值与耗时，再分别测试不同参数组合（如 `IVF` 的 `nprobe=1` 与 `nprobe=10`，`HNSW` 的 `ef_search=32` 与 `ef_search=128`），汇总出 `Build(s)`、`Query(ms)` 和 `Recall@K` 三项核心指标。
* **`print_selection_guide` 与 `main**`：在 `50000` 条 `128` 维向量、`200` 条查询、`top_k=10` 的设置下打印对比表，并给出 `Flat`（小规模/要求零误差）、`IVF`（中大规模、平衡内存与速度且可调 `nprobe`）、`HNSW`（低延迟高召回、内存充足）的选型参考。

---
### 4. 运行结果
<img width="791" height="329" alt="6318bbf0-c2e6-4b24-b79d-39cd3a2c9fe2" src="https://github.com/user-attachments/assets/1b009e88-c7a9-4372-81c3-d6d3a86585cc" />
