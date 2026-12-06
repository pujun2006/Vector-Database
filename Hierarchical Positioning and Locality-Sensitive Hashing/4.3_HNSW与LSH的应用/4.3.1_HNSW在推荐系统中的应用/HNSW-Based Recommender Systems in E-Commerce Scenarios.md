HNSW-Based Recommender Systems in E-Commerce Scenarios.py代码实现了一个**融合商品属性过滤与分层图检索的电商推荐召回原型**，把“向量空间近邻搜索”与“类目、价格、库存等业务过滤条件”串联在了一起。

---

### 一、 数据模型与距离计算

* **`ProductItem` 数据类：** 封装了 `item_id`、`category`（类目）、`price`（价格）与 `in_stock`（是否有货），作为向量索引之外的业务元数据。
* **`generate_ecommerce_data`：** 生成零均值正态分布的 `item_vectors`（形状 `(500, 32)`）与 `user_vector`（形状 `(32,)`），避免 `[0, 1)` 均匀分布将点簇集中在单一象限；同时随机生成 5 类商品元数据与约 90% 的有货比例。
* **`cosine_distance`：** 计算 `1.0 - sim`（裁剪到 `[0.0, 2.0]`）并将零范数边界安全映射到 `1.0`，让“距离越小越相似”与堆排序（最小堆/最大堆）保持一致。

---

### 二、 `EcommerceHNSWIndex` 核心机制

#### 1. 分层构图（`_sample_level`、`build`、`_connect_bidirectionally`）

* **指数衰减层级采样：** `_sample_level` 通过 `-math.log(u) * self.m_l` 分配节点最高层 `level`，使高层保留少量长跳板节点、底层保留全部节点的精细邻接关系。
* **两阶段增量插入：**
1. 从全局最高层 `max_layer` 贪心下沉到 `level + 1` 层（每层 `ef=1`），快速定位局部入口。
2. 在 `min(level, max_layer)` 到 `0` 层执行 `_search_layer` 寻找近邻，建立双向连接；若某节点邻居数超过 `m`，按余弦距离升序裁剪保留最近的 `m` 条边。
3. 当新节点层级超过当前 `max_layer` 时，更新全局入口点 `entry_point` 与最高层号。



#### 2. 层内搜索与业务过滤（`_search_layer`、`_pass_filter`、`search_candidates`）

* **`_search_layer` 双堆机制：** 用最小堆 `candidates` 按距离从小到大扩展节点，用最大堆 `results`（存负距离）维持最多 `ef` 个较优候选，配合 `visited` 集合避免重复访问，并在当前最优候选已满且队头距离更差时提前剪枝。
* **元数据过滤与扩大 `ef`：** `_pass_filter` 校验库存、类目与价格上限。当存在 `category` 或 `max_price` 过滤条件时，`search_candidates` 将底层搜索宽度扩大到 `max(base_ef, top_k * 4)`，降低底层候选经过业务过滤后不足 `top_k` 的风险。

---

### 三、 推荐封装与评测主流程

* **`recommend_products`：** 调用 `search_candidates`（默认 `only_in_stock=True`）并将命中结果整理为包含 `item_id`、`category`、`price` 与 `similarity` 的结构化字典列表。
* **`__main__` 评测闭环：**
* 统计构图耗时 `build_ms` 与单次带过滤查询耗时 `query_ms`。
* 筛选出满足相同过滤条件的商品子集，计算精确余弦相似度 `Top-5`，对比 HNSW 结果的交集比例得到过滤后 `Recall@5`，并逐条打印推荐明细。



---

### 四、 运行结果
<img width="746" height="195" alt="36ec88f5-6b0e-447d-9429-3eee564194d5" src="https://github.com/user-attachments/assets/db14dd07-4f41-44a3-95f6-b7953c501c61" />

---
### 五、 实现特点与可继续优化之处

* **亮点：** 真正使用了分层图检索而非全量暴力扫描，并在候选阶段接入了类目、价格、库存过滤与召回率对照。
* **待扩展方向：** 当前过滤发生在底层 `ef` 候选集之后，若过滤条件极严或商品量级扩大，可进一步探索**过滤前扩大探测/回退策略**、**按类目分片建图**或**将召回结果交由精排模型做二次打分**；纯 Python 逐节点算距在万级以上规模时也会有较大循环开销。
