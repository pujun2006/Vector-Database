Data Sharding.py代码实现了一个**支持全局向量 ID 映射、多分片并行/遍历检索归并，并具备动态拆分（`split_shard`）、动态合并（`merge_shards`）与自动重平衡（`rebalance`）能力的 FAISS 分片管理器（`DynamicShardManager`）**。它在 10,000 条 128 维随机向量上演示了从初始 KMeans 聚类分片到动态调整分片规模与验证检索结果的完整过程。

如图所示，动态分片的核心在于通过元数据/映射管理分片归属，并在容量或负载失衡时执行拆分与合并，同时保持查询路由对上层调用方透明。

---

### 一、 核心数据结构与辅助方法

1. **`self.shards` 字典存储结构**
* 每个分片以自增 `shard_id` 为键，保存三项内容：
* `"vectors"`：该分片持有的连续 `float32` 向量数组；
* `"ids"`：该分片对应的原始全局向量 ID（`int64`）；
* `"index"`：包装后的 `faiss.IndexIDMap(faiss.IndexFlatL2(dimension))` 索引实例。


* 保留原始 `"vectors"` 和 `"ids"` 的意义在于：当分片发生拆分或合并时，可以直接取出子集重新聚类或拼接，无需从外部原始大数组重新切片。


2. **`_build_index(vectors, ids)` 与 `_register_shard(vectors, ids)**`
* `_build_index` 使用 `faiss.IndexIDMap` 配合 `add_with_ids` 入库，确保 `search` 返回的是**原始数据集中的全局 ID**，而不是单个分片内部的 `0..N-1` 局部行号。
* `_register_shard` 统一分配新的 `shard_id`、规范内存连续性（`np.ascontiguousarray`）并登记分片记录。



---

### 二、 分片初始化、动态调整与检索逻辑

| 方法 | 核心职责 | 关键实现细节 |
| --- | --- | --- |
| `init_shards(data, num_shards)` | 基于 KMeans 做初始分片 | 生成 `0..N-1` 全局 ID，用 `KMeans` 聚类划分向量，按簇掩码注册各个初始分片。 |
| `split_shard(shard_id, num_parts)` | 拆分单个过大分片 | 校验分片存在性与样本数充足后，对分片内向量做二次 `KMeans(n_clusters=num_parts)`，删除原分片并注册拆分后的子分片。 |
| `merge_shards(shard_ids)` | 合并多个分片 | 校验分片数量与存在性，沿第 0 轴拼接多个分片的 `vectors` 与 `ids`，移除旧分片并注册为一个新分片。 |
| `rebalance()` | 自动容量均衡 | 先遍历超过 `max_shard_size` 的分片执行拆分；再循环将低于 `min_shard_size` 的小分片按样本数升序两两合并，直到无满足合并条件的小分片。 |
| `search(query_vector, k)` | 多分片 Top-K 归并检索 | 遍历所有分片调用 `index.search`（对每个分片取 `min(k, index.ntotal)` 并过滤 `-1`），汇总所有候选 `(距离, 全局ID)` 后按距离升序排序并截取前 `k` 条。 |
| `summary()` | 查看分片规模分布 | 返回按 `shard_id` 排序的 `{shard_id: 向量数量}` 字典，便于观察每次拆分/合并前后的变化。 |

---

### 三、 `main()` 执行流程与工程注意事项

* **四步演示链路：**
1. **初始分片与检索：** 切分为 5 个分片，打印各分片大小及初始 Top-5 `(全局ID, L2距离平方)`。
2. **显式拆分：** 找到当前样本最多的分片拆分为 2 份，观察分片数量增加与样本重新分配。
3. **显式合并：** 取出当前前两个分片合并为 1 个新分片，观察分片数量减少与样本汇总。
4. **自动重平衡与复查：** 调用 `rebalance()` 按 `max_shard_size=2600`、`min_shard_size=1200` 自动调节，并再次执行 `search` 校验结果。
<img width="1780" height="300" alt="91aae54a-c998-4691-a1f1-2a4882953cf3" src="https://github.com/user-attachments/assets/d3cc3568-87ad-4afd-b3de-2677aa5dde20" />


* **工程边界与潜在改进点：**
* **精确检索一致性：** 因为各分片底层使用的是精确的 `IndexFlatL2` 并保留了全局 ID，只要归并排序正确，拆分、合并或重平衡后同一查询的 Top-K 全局 ID 与距离应保持一致；若后续把分片内索引替换为 `IndexIVFFlat` 或 `IndexHNSWFlat`，聚类边界与图结构变化可能带来轻微近似差异。
* **重复调用 `KMeans` 的开销：** `init_shards` 与 `split_shard` 每次都重新拟合 `KMeans`，在更大数据集或高频动态调整场景下，需评估聚类耗时与增量更新策略。
* **大规模分片检索效率：** 当前 `search` 采用串行遍历各分片并全量收集候选后排序；当分片数较多或并发较高时，可改用线程池并行查询各分片，或借助分片质心先做粗筛以减少无关分片访问。
