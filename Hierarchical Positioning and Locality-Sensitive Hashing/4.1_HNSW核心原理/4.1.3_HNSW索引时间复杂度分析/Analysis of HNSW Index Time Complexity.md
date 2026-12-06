Analysis of HNSW Index Time Complexity.py代码实现了一个可量化评估构建耗时、查询耗时、加速比与召回率（Recall@k）的 **HNSW（Hierarchical Navigable Small World）** 向量检索索引，并提供了与暴力精确检索（`brute_force_knn`）的对比评测流程。

---

### 1. 数据生成与索引初始化

* **`generate_vectors`**：使用 `np.random.default_rng(seed)` 生成形状为 `(num_vectors, dimensions)` 的 `float32` 随机向量数组，分别用于构建索引库（`seed=42`）与生成独立测试查询集（`seed=123`）。
* **`HNSW.__init__`**：
* `m`：非零层单节点最大连边数基准；第 `0` 层节点最密集，连接上限设为 `m_max0 = 2 * m`。
* `ef_construction` / `ef_search`：建图阶段与查询阶段的动态候选集（Beam）容量，控制图质量/召回率与计算开销的权衡。
* `ml = 1.0 / math.log(m)`：层级衰减系数，使高层的节点数按指数级递减。
* 索引核心属性包括 `vectors`（向量列表）、`node_levels`（各节点最高层号）、`layers`（逐层邻接集合列表 `layers[level][node_id]`）以及全局入口 `entry_point` 与最高层 `max_layer`。



---

### 2. 距离度量、层内搜索与选边策略

* **`_dist` 与 `_random_level`**：
* `_dist` 计算两向量的**平方欧氏距离**（`np.dot(diff, diff)`），与标准欧氏距离单调等价，但省去了 `np.sqrt` 开方开销；仅在 `search` 最终返回结果时再做一次 `math.sqrt`。
* `_random_level` 通过逆变换采样 `-math.log(u) * self.ml` 生成非负整数层号（`max(..., 1e-12)` 避免对 `0` 取对数）。


* **`_search_layer`（层内束搜索 Beam Search）**：
* 维护最小堆 `candidates`（存 `(dist_sq, node_id)`，每次弹出当前最近未扩展节点）和最大堆 `results`（存 `(-dist_sq, node_id)`，保留当前最优的至多 `ef` 个候选）。
* 当 `candidates` 堆顶距离已大于 `results` 中最远候选距离（`-results[0][0]`）且结果集已满 `ef` 时提前终止，随后按距离升序返回排序结果。


* **`_select_neighbors_heuristic` 与 `_trim_connections**`：
* 启发式选边按距离从小到大遍历候选点：若某候选点到“已选近邻”的距离小于它到中心点的距离，说明该方向已被更近的邻居“遮挡”（`occluded`），先归入 `discarded`；若未选满 `max_m` 个，再从 `discarded` 补齐。这样可避免同一方向上的冗余短边，提升图跨越区域的导航性。
* `_trim_connections` 在邻居数量超出上限时触发重选，并同步移除被剔除邻居上的反向边。



---

### 3. 建图（`insert` / `build`）与查询（`search`）

#### 插入与建图流程

1. **分配层级并建空邻接表**：为新向量分配 `node_id` 与随机 `level`，必要时扩展 `self.layers`，在 `0` 到 `level` 层初始化空邻居集合。首个节点直接成为 `entry_point` 与 `max_layer`。
2. **高层贪心下沉**：从 `max_layer` 逐层向下到 `level + 1`，在每层沿邻居做贪心游走，持续切换到距离更近的节点，直到局部收敛。
3. **逐层建边与双向维护**：从 `min(level, max_layer)` 到第 `0` 层，调用 `_search_layer` 搜出 `ef_construction` 个候选点，经 `_select_neighbors_heuristic` 选出至多 `self.m` 个邻居，建立双向连接并对受影响邻居执行 `_trim_connections`，同时把本层候选集作为下一层的入口 `entry_ids`。
4. **更新顶层入口**：若新节点的 `level` 超过当前 `max_layer`，则更新 `max_layer` 与 `entry_point`。`build` 只是按顺序对批量向量调用 `insert`。

#### 查询流程

1. 从 `entry_point` 出发，在 `max_layer` 到第 `1` 层执行贪心下降，快速逼近查询向量所在区域。
2. 到达第 `0` 层后，调用 `_search_layer(..., ef=ef, level=0)` 扩大候选集精搜，截取前 `k` 个结果并还原欧氏距离返回。

---

### 4. 效率与召回率评测（`brute_force_knn` 与 `evaluate_efficiency`）

* **`brute_force_knn`**：计算查询向量与全库所有向量的欧氏距离，用 `np.argpartition` 取出前 `k` 个最小距离下标并排序，作为精确真值（Ground Truth）与耗时基线。
* **`evaluate_efficiency`**：
* 统计全量建图耗时与暴力检索总耗时。
* 在 `ef_search` 取 `[5, 10, 20, 50]` 时分别运行查询，计算单次平均耗时、相对暴力检索的加速比（`bf_time / hnsw_time`），以及 **Recall@k**（预测 Top-k 与真实 Top-k 交集大小除以 `k` 的均值），直观展示 `ef_search` 增大时“召回率上升、加速比下降”的权衡关系。
---
### 5. 运行结果
<img width="853" height="190" alt="c166d5da-337e-49b1-8745-2e435232d8b2" src="https://github.com/user-attachments/assets/cc11df22-15ac-4476-968d-0bb77f9097b3" />
