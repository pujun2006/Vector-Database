Common Data Structures.py代码演示了向量检索（Approximate Nearest Neighbor, ANN）中三种经典的索引/切分思想的教学级实现：**倒排索引（IVF 聚类分桶）**、**图索引（kNN 图 + 贪心游走）**，以及**按规则分区检索（Partitioning）**。下面按模块拆解逻辑、关键细节与工程局限。

---

### 数据准备部分

```python
np.random.seed(42)
data_vectors = np.random.rand(100, 5)
query_vector = np.array([0.5, 0.5, 0.5, 0.5, 0.5])

```

* 固定随机种子 `42`，生成 `100` 条 `5` 维、取值落在 `[0, 1)` 的均匀分布向量作为底库。
* `query_vector` 为中心点 `[0.5, 0.5, 0.5, 0.5, 0.5]`，用于测试三种方法返回欧氏距离最近的 Top-3 向量。

---

### 1. 倒排索引（`InvertedIndex`：IVF 聚类分桶 + 选桶检索）

核心思路是“**先粗筛质心桶，再精算桶内距离**”，避免全量扫描。

* **`build(vectors)`**：
* 用 `KMeans(n_clusters=10, ...)` 将 100 条向量聚成 10 个簇。
* 构建 `self.index`（`桶ID -> [向量ID列表]`），相当于传统文本倒排索引中的 `词项 -> 文档ID列表`。


* **`search(vectors, query_vec, top_k=3, nprobe=2)`**：
* 计算 `query_vec` 到 10 个聚类中心的欧氏距离（`np.linalg.norm(..., axis=1)`），用 `np.argsort` 挑出最近的 `nprobe`（此处为 `2`）个桶。
* 收集这两个桶内的候选向量 ID，计算精确欧氏距离后排序取前 `top_k` 个。
* `max(1, min(nprobe, self.n_clusters))` 防止 `nprobe` 越界或小于 1。



> **注意**：当前代码用 `vectors[idx]` 读原始向量算精距，这属于未压缩的 IVF；工业界（如 Faiss `IndexIVFFlat` / `IndexIVFPQ`）通常还会结合乘积量化（PQ）压缩向量或做残差编码。

---

### 2. 图索引（`GraphIndex`：kNN 图 + 贪心搜索）

核心思路是“**把向量当节点，近邻关系当边，沿着邻居跳向查询点**”。

* **`build_graph(k=5)`**：
* 用 `NearestNeighbors(n_neighbors=k + 1)` 找每个向量的最近邻。
* 因为最近邻第 0 个通常是自身（距离为 0），循环里用 `if int(idx) != i` 剔除自环，再截断取前 `k` 个邻居存入邻接表 `self.graph`。


* **`search(query_vec, top_k=3, start_id=0, max_steps=50)`**：
* 从 `start_id` 出发，维护 `visited`（已算过距离的节点集合，防止重复计算与死循环）和 `candidates`（`节点ID -> 距离` 字典）。
* **贪心前进**：遍历当前节点未访问的邻居，若找到比当前距离更近的邻居，就跳过去继续走。
* **回溯/重启兜底**：当某点周围没有更近邻居时，不会立刻停死，而是从 `candidates` 里按距离升序挑出“还有未访问邻居的节点”继续扩展（类似 beam/贪心扩展的简化版），直到没有可扩节点或达到 `max_steps`。
* 最后对 `candidates` 按距离排序输出 `top_k` 及实际访问的节点数。



> **注意**：纯 kNN 图在长尾或跨簇跳转时容易陷入局部最优，真实系统（如 HNSW）会引入多层结构、长程连接或启发式选边策略来提升召回率与路由效率。

---

### 3. 分区技术（`Partitioning`：按规则切分数据并在目标分区内检索）

核心思路是“**按确定性规则硬切分空间，只进对应分区查**”。

* **`assign_to_partitions()`**：
* 仅看第 `0` 维特征 `vec[0]`，乘以 `num_partitions`（10）后取整得到分区号，并用 `max(0, min(..., num_partitions - 1))` 做边界钳位，防止 `vec[0] == 1.0` 时越界成 `10`。


* **`search_in_partition(partition_id, query_vec, top_k=3)`**：
* 只算指定 `partition_id` 内向量的欧氏距离并返回 Top-3。



> **注意**：只按单维（`vec[0]`）切分在边界附近有明显缺陷——如果 `query_vector[0]` 刚好卡在 `0.5` 边界上，距离极近但 `vec[0] = 0.499` 的向量可能被分到上一个分区而漏检；此外在高维数据中，单维分布往往不足以代表整体相似性。

---

### 运行结果
<img width="1265" height="198" alt="9efccb5a-b56b-4409-bdd4-8b8996c5ff8d" src="https://github.com/user-attachments/assets/0969deec-a2a4-4fc3-a33d-54a7e258339e" />

---
### 三种方法横向对比

| 维度 | 1. 倒排索引（IVF） | 2. 图索引（kNN 贪心） | 3. 规则分区（Partitioning） |
| --- | --- | --- | --- |
| **空间划分方式** | 数据驱动（K-Means 聚类质心） | 邻接关系驱动（近邻连边） | 规则/元数据驱动（本例按第 0 维分箱） |
| **检索过程** | 查最近 `nprobe` 个桶 → 桶内算距 | 从起点沿邻居贪心逼近 → 汇总候选集 | 定位目标分区 → 分区内算距 |
| **召回率可控性** | 调 `nprobe` 即可权衡速度与召回 | 受图连通性、起点、搜索步数影响 | 边界样本易被切断，召回受限于规则 |
| **典型适用场景** | 中大规模向量库，兼顾内存与检索速度 | 高召回、低延迟的稠密向量检索 | 带有强业务过滤/分片规则（如租户、时间、类目）的场景 |
