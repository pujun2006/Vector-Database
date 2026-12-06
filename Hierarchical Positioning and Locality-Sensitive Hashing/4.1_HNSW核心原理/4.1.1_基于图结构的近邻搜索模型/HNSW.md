HNSW.py代码是一个教学级的 **HNSW（分层可导航小世界图）** 索引实现，完整串联了分层分配、启发式选边、双向建图与裁剪、自顶向下贪心降维、底层束搜索（Beam Search）五大核心模块。

---

### 1. 初始化与数据结构（`__init__`）

```python
self.m = m
self.m_max0 = 2 * m
self.ef_construction = ef_construction
self.ef_search = ef_search
self.ml = 1.0 / math.log(m) if m > 1 else 1.0

```

* **`m` 与 `m_max0`：** 控制每个节点在非 $0$ 层和第 $0$ 层的最大出边/连边上限。第 $0$ 层节点最全、承担最终精细收敛，因此允许最多 `2 * m` 条边；高层偏重快速跳步，限制为 `m` 条边。
* **`ml`：** 层级衰减系数（通常取 $1 / \ln(M)$），决定节点登上高层的概率衰减快慢。
* **核心状态字段：**
* `self.vectors`：按插入顺序保存向量数组，下标即为节点 `node_id`。
* `self.layers`：列表结构，`layers[level][node_id]` 为一个 `set`，存储该节点在 `level` 层的邻居 ID。
* `self.entry_point` 与 `self.max_layer`：记录全局最高层号及该层入口节点。



---

### 2. 层级采样与层内搜索（`_random_level` & `_search_layer`）

#### 指数衰减分配层级（`_random_level`）

```python
u = max(self.rng.random(), 1e-12)
return int(-math.log(u) * self.ml)

```

利用均匀分布随机数 $u \in (0, 1)$ 通过 $-\ln(u) \cdot m_L$ 生成指数分布随机变量并取整。结果是**绝大多数节点只停留在第 $0$ 层，少数节点进入中间层，极少数成为顶层枢纽**。

#### 双堆驱动的层内搜索（`_search_layer`）

在指定层级 `level` 从 `entry_ids` 出发寻找距离 `query` 最近的候选集（最多 `ef` 个）：

* **`candidates`（最小堆 `(dist, node_id)`）：** 每次弹出当前距离 `query` 最近的未扩展节点，保证优先向最有希望的方向扩散。
* **`results`（最大堆 `(-dist, node_id)`）：** 维护当前找到的最好 `ef` 个结果。堆顶 `results[0]` 的距离 `-results[0][0]` 即为当前结果集中的**最差距离（`furthest_dist`）**。
* **剪枝与终止条件：**
1. 新邻居距离 `d` 只有小于 `furthest_dist`（或 `results` 未满 `ef`）时才值得入队与入结果集；
2. 当 `candidates` 堆顶距离已经大于 `furthest_dist` 且结果集已满 `ef` 时，后续节点不可能改善当前前 `ef` 名，直接 `break` 提前结束。



---

### 3. 启发式多样性选边（`_select_neighbors_heuristic`）

这是保证图具备“可导航性”的关键函数，避免所有连边集中在同一方向形成冗余：

1. **按距离升序遍历候选点：** 先考察离中心节点 `center_id` 最近的候选点 `cand_id`。
2. **遮挡/同向判断（`is_occluded`）：** 检查已选邻居 `sel_id` 到 `cand_id` 的距离是否小于 `cand_id` 到 `center_id` 的距离。若成立，说明 `cand_id` 与已有邻居距离较近、方向高度重合，将其暂放入 `discarded`，优先保留其他方向上的点。
3. **补足机制：** 若启发式过滤后选出的边数不足 `max_m`，再从 `discarded` 中按距离由近到远补齐，保证连接度不会过低。

---

### 4. 节点插入流程（`insert`）

插入新向量 `vec` 分为三个阶段：

1. **初始化与首节点处理：** 分配 `node_id` 与随机最高层 `node_level`，补齐 `self.layers` 层数；若是第一个节点，直接设为 `entry_point` 和 `max_layer` 并返回。
2. **自顶向下贪心降维（`max_layer` 到 `node_level + 1`）：** 在高于 `node_level` 的每一层做单点贪心移动（每次挑出距离 `vec` 更近的邻居作为新 `curr_obj`），快速把搜索位置拉到 `vec` 所在邻域附近，但不在这几层为新节点建边。
3. **逐层建边与双向裁剪（`min(node_level, max_layer)` 到 `0`）：**
* 在每一层调用 `_search_layer`（宽度为 `ef_construction`）获取候选集，再用 `_select_neighbors_heuristic` 选出最多 `m` 个邻居。
* 建立双向边 `node_id <-> nb`。
* **邻居超限裁剪：** 若某邻居 `nb` 的连接数超过该层上限 `max_conn`（第 $0$ 层为 `2 * m`，其余层为 `m`），重新用 `_select_neighbors_heuristic` 为 `nb` 筛选保留 `max_conn` 条边，并同步清理被裁剪掉的反向残留边（`discard`），防止图结构失衡。
* 将本层找到的候选节点作为下一层的 `entry_ids` 继续向下建边。


4. **更新全局最高层入口：** 若 `node_level > self.max_layer`，更新 `max_layer` 和 `entry_point`。

---

### 5. 查询检索流程（`search`）

查询 `query` 的前 `k` 个近邻分为两步：

1. **高层贪心下沉（`max_layer` 到 `1`）：** 从全局入口 `entry_point` 出发，逐层执行贪心搜索，每层收敛到局部更近点后作为下一层起点，快速逼近目标区域。
2. **第 $0$ 层束搜索（`level=0`）：** 在包含全部节点、连边最密的 `0` 层调用 `_search_layer(..., ef=max(ef_search, k), level=0)`，利用动态候选集绕开单一贪心容易卡死的局部最优，最终截取前 `k` 个 `(dist, node_id)` 返回。

---

### 6. 运行结果
<img width="605" height="120" alt="53d354a3-415b-45ba-84a7-f9ae0f475fa3" src="https://github.com/user-attachments/assets/6da4f154-19c0-4f70-beb9-0f5d75886ec6" />

---
### 7. 可进一步完善的工程细节

* **距离度量可扩展：** 当前 `_dist` 写死了欧氏距离 `np.linalg.norm(v1 - v2)`；实际工程中通常会抽象为支持欧氏距离（L2）、余弦相似度/距离、内积（IP）的统一接口。
* **反向边裁剪的对称性：** 目前在邻居 `nb` 被裁剪时，清理了 `cand_x` 指向 `nb` 的边（`discard(nb)`），但在高并发或大规模图维护中，有时也会保留部分单向边以提升可达性，需结合具体图变体权衡。
* **维度与性能：** 示例中使用的是 `50` 条二维向量，适合观察行为；在更高维度或更大规模数据时，频繁在 Python 层做向量减法和循环会成为性能瓶颈，生产环境通常用 C++/Rust 或 NumPy 批量化实现。
