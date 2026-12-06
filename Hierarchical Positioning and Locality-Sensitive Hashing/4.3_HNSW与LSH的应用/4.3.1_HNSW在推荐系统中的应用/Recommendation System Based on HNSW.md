Recommendation System Based on HNSW.py代码实现了一个**基于分层可导航小世界（HNSW）图索引的余弦相似度推荐召回原型**，覆盖了数据生成、余弦距离计算、增量建图、层内候选队列搜索、Top-K 召回以及与全量精确检索的 `Recall@5` 对比评测。

---

### 一、 数据与距离度量模块

* **`generate_rec_data(num_items, dimensions, seed)`**
使用 `np.random.default_rng(seed)` 生成零均值正态分布的物品向量矩阵 `item_vectors`（形状 `(500, 32)`）与用户兴趣向量 `user_vector`（形状 `(32,)`）。零均值分布让向量均匀散布在原点周围，避免 `[0, 1)` 正象限集中带来的方向偏差。
* **`cosine_distance(a, b)`**
将余弦相似度转换为余弦距离 `1.0 - sim`（裁剪到 `[0.0, 2.0]`），并处理零向量边界情况（范数小于 `1e-12` 时返回 `1.0`）。距离越小代表向量方向越接近，与后续最小堆、最大堆的“距离越小越优”排序逻辑保持一致。

---

### 二、 `HNSWRecommenderIndex` 核心机制

#### 1. 初始化与分层参数（`__init__`）

* `m`：每个节点在各层保留的最大邻居数上限。
* `ef_search`：在线查询时底层动态候选队列宽度，控制搜索广度与延迟的权衡。
* `m_l = 1.0 / math.log(max(m, 2))`：指数层级衰减系数，用于控制高层稀疏节点与底层稠密节点的比例。
* 维护 `graphs`（逐层邻接表 `dict[int, list[int]]`）、`node_levels`（各节点最高层号）、`entry_point`（当前最高层入口节点）与 `max_layer`。

#### 2. 构图与双向连边（`_sample_level`、`build`、`_connect_bidirectionally`）

* **指数采样层级：** `_sample_level` 通过 `-math.log(u) * self.m_l` 随机决定新节点的最高层号 `level`，使多数节点仅出现在底层，少数节点跃升至高层充当“高速路跳板”。
* **两阶段插入：**
1. 从 `self.max_layer` 贪心下沉至 `level + 1` 层（每层 `ef=1`），快速定位新节点在高层附近的入口。
2. 在 `min(level, self.max_layer)` 到 `0` 层执行 `_search_layer` 寻找近邻，调用 `_connect_bidirectionally` 建立双向边，并在单节点出度超过 `m` 时按距离升序裁剪保留最近的 `m` 个邻居。


* 当新节点 `level` 超过当前 `max_layer` 时，更新全局入口点与最高层记录。

#### 3. 层内候选队列搜索与 Top-K 召回（`_search_layer`、`search_top_k`、`recommend_items`）

* **`_search_layer` 双堆维护：**
* `candidates`（最小堆）：按距离从小到大弹出当前最有可能接近目标的节点继续扩展。
* `results`（最大堆，存负距离）：维护当前找到的至多 `ef` 个较优候选；当弹出节点的距离大于当前第 `ef` 优距离（`worst_dist`）且队列已满时提前终止扩展。
* `visited` 集合防止同一节点重复入队与重复算距。


* **`search_top_k` 与 `recommend_items`：**
* 从最高层到第 `1` 层以 `ef=1` 贪心寻路并逐层下沉；到达第 `0` 层后以 `ef=ef_search` 扩展候选集，将距离还原为余弦相似度 `1.0 - dist` 后截取前 `top_k` 个结果。



---

### 三、 基准评测与实现细节

* **`__main__` 评测闭环：**
* 分别用 `time.perf_counter()` 记录建图耗时 `build_ms` 与单次召回耗时 `query_ms`。
* 计算全量精确余弦相似度的 `Top-5` 集合，与 HNSW 召回结果的交集比例即为 `Recall@5`，直观验证近似检索在极低耗时下的召回表现。


* **实现特点与可改进空间：**
* 代码完整实现了分层构图、双向裁剪、双堆搜索与召回评估，逻辑清晰；但纯 Python 层循环与逐点距离计算在节点数或维度进一步增大时会有明显解释器开销，同时当前邻居裁剪采用按距离截断而非启发式多样性过滤，后续在更大规模数据集上可进一步对比量化（如 PQ/SQ）或批量距离计算优化。
---

### 四、 运行结果
<img width="1211" height="85" alt="d5441046-0e07-42d4-8d1f-30d96597f588" src="https://github.com/user-attachments/assets/144386d8-895f-494c-8291-8c952fa7cda7" />
