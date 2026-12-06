Construction and Updating of Hierarchical Search Paths.py代码实现了一个支持搜索路径追踪（`trace`）**和**删除后局部重连优化（`delete_and_optimize`）的 **HNSW（Hierarchical Navigable Small World，分层导航小世界）** 近似最近邻索引。高层节点稀疏、连边跨度大，负责快速逼近目标区域；底层节点密集，负责精细局部搜索。

---

### 1. 初始化与核心状态（`__init__`）

* **关键超参数**：
* `m`：非零层单节点最大连接数基准；第 `0` 层因节点最密集，最大连接数放宽为 `m_max0 = 2 * m`。
* `ef_construction` / `ef_search`：建图与查询时的动态候选集（Beam）大小，越大召回率越高、耗时越长。
* `ml = 1.0 / math.log(m)`：控制随机层高分布的缩放因子，使高层节点呈指数级稀疏。


* **索引状态存储**：
* `vectors`：按插入顺序存放向量，`node_id` 即列表下标。
* `deleted`：已逻辑删除的 `node_id` 集合。
* `node_levels`：记录每个节点被分配的最高层号。
* `layers`：`layers[level][node_id]` 为该节点在 `level` 层的邻居 `set`。
* `entry_point` 与 `max_layer`：全局搜索入口节点及当前最高层号。



---

### 2. 核心辅助方法

* **`_dist` 与 `_random_level**`：使用欧氏距离（`np.linalg.norm`）；通过逆变换采样 `-ln(u) * ml` 生成非负整数层号（用 `1e-12` 下限防止 `log(0)`）。
* **`_search_layer`（层内 Beam Search）**：
* 维护最小堆 `candidates`（按距离升序扩展）和最大堆 `results`（存 `-dist`，保留当前最优的至多 `ef` 个节点）。
* 当堆中最近待扩展节点距离已超过当前第 `ef` 名距离，且结果集已满 `ef` 时提前结束搜索。
* `allow_deleted=True` 在建图或修路时允许把已删节点当“跳板”维持连通；仅在最终 `search` 时传 `allow_deleted=False` 过滤已删节点。


* **`_select_neighbors_heuristic` 与 `_trim_connections`**：
* **多样性选边**：按到中心点距离升序遍历候选点。若某个候选点 `cand_id` 到“已选近邻 `sel_id`”的距离小于它到中心点的距离（说明 `sel_id` 挡在中间、方向更近），则视为被遮挡（`occluded`），先放入 `discarded`；若选不满 `max_m` 个，再从 `discarded` 补齐，避免连边扎堆在同一方向。
* **连接裁剪**：当某节点连边超过上限时，重新启发式选边并同步清理被剔除邻居上的反向边。



---

### 3. 插入、删除重连与查询流程

#### 增量插入（`insert`）

1. **分配层高与建层**：追加向量并生成 `node_level`，按需扩容 `self.layers`。首个节点直接成为 `entry_point` 与 `max_layer`。
2. **自顶向下贪心降维**：从 `max_layer` 到 `node_level + 1`，在每层做贪心游走，找到距离 `vec` 更近的节点并切换，直到到达 `node_level` 的上一层。
3. **逐层建边与双向维护**：从 `min(node_level, max_layer)` 向下到第 `0` 层，调用 `_search_layer` 获取候选集，启发式选出 `selected` 邻居，建立双向连接并对受影响邻居执行 `_trim_connections`。
4. **更新全局入口**：若新节点层高刷新 `max_layer`，则将其设为新的 `entry_point`。

#### 删除与局部重连优化（`delete_and_optimize`）

1. **标记删除与断边**：将 `target_id` 加入 `deleted`，自 `min(top_l, max_layer)` 向下遍历各层，先移除其他节点指向 `target_id` 的边。
2. **局部重连**：对 `target_id` 的原邻居 `nb`，收集 `nb` 现有邻居以及“其他原邻居及其活跃邻居”组成 `relink_pool`，重新做启发式选边并补充连接，减少因删点导致的局部断路。
3. **入口兜底**：若 `entry_point` 恰被删除，从最高层向下寻找第一个活跃节点作为新入口。

#### 分层搜索（`search`）

1. **高层路由追踪**：从 `max_layer` 到第 `1` 层执行贪心下降，把每层实际走过的节点序列存入 `trace[f"layer_{l}"]`。
2. **第 0 层精搜**：从高层落点出发执行 `_search_layer(..., level=0, allow_deleted=False)`，记录候选 ID 列表 `trace["layer_0_top_ef"]`，并返回距离最近的 `k` 条结果。

---

### 4. 示例运行逻辑与工程细节提示

* **`__main__` 演示**：生成 40 个二维随机向量并查询 `[0.5, 0.5]` 的 Top-3，随后删除第 1 近邻并再次检索，可直观看到删除前后搜索路径与近邻排序的变化。
* **工程注意点**：
* **逻辑删除不回收下标**：删除节点仅加入 `self.deleted` 而不从 `self.vectors` 移除，好处是现有 `node_id` 编号不会错位，代价是长期频繁删除会导致内存占用不释放。
* **局部重连对称性**：在 `delete_and_optimize` 中，先让 `nb` 选出 `selected` 并加边，再对 `sel_id` 调用 `_trim_connections`；若 `sel_id` 因超限裁剪掉了 `nb`，`nb` 的邻居集合中仍可能保留 `sel_id`（形成单向边）。
* **随机源独立**：示例中的 `np.random.seed(42)` 控制测试数据生成，类内部的 `self.rng` 控制节点随机层高，两者相互独立。
---
### 5. 运行结果
<img width="1245" height="136" alt="61587728-e97a-4b39-aa63-9e48a831fce6" src="https://github.com/user-attachments/assets/2b06e3a6-a28e-4dd6-a2aa-a8b80cbb1733" />
