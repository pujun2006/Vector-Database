Semantic Search System Based on a Distributed Architecture.py代码实现了一个**模拟分布式分片语义检索与 HTTP 接口服务原型的 Python 程序**，整体链路为：**语义向量编码 $\rightarrow$ 按路由键分片写入各 `ShardNode` $\rightarrow$ 线程池并行 Scatter 检索与按查询全局 Gather 归并 $\rightarrow$ 暴露 Flask REST 接口与本地演示主流程**。

---

### 1. 语义向量编码与分片节点（`encode_semantic_vectors`、`ShardNode`、`indices_to_iter`）

* **`encode_semantic_vectors`**：用带主题锚点（如 `"向量"`、`"检索"`、`"语义"`、`"分布式"`、`"分片"`、`"美食"`）与确定性词元扰动叠加生成 `float32` 向量并做 L2 归一化，模拟具备语义聚类的向量表示（实际生产中可替换为 BGE、E5 或 Sentence-Transformers 等模型编码）。
* **`ShardNode`**：封装单个逻辑分片节点：
* 根据 `metric`（`"IP"` 内积或 `"L2"` 欧氏距离）创建独立的 `faiss.IndexFlatIP` 或 `faiss.IndexFlatL2` 索引，并维护 `records` 列表建立**局部行号到全局 `doc_id` 与原文 `text**` 的映射。
* `add_items` 使用 `self._write_lock` 保护写入与元数据追加，保证并发写入安全；`search_shard` 在索引为空或查询为空时安全返回空列表，并对 `k = min(top_k, self.index.ntotal)` 做边界裁剪，将局部检索结果转换为附带 `shard_id` 与 `score` 的字典列表。



---

### 2. 分片协调器与 Scatter-Gather 检索（`DistributedSemanticCluster`）

* **ID 分配与路由（`_allocate_doc_id`、`_route_shard`）**：通过线程安全自增序号生成全局文档 ID（如 `doc_000001`），再按字符加权取模将记录路由到指定分片（`0` 到 `num_shards - 1`）。
* **分片入库（`ingest_texts`）**：先按目标分片将向量与记录归桶，再按分片批量调用 `np.vstack` 与 `add_items` 写入，减少单条逐次调用的开销。
* **并行分发与全局归并（`scatter_gather_search`）**：
* **Scatter**：借助 `ThreadPoolExecutor(max_workers=self.num_shards)` 向所有分片并行提交 `search_shard`，通过 `as_completed(..., timeout=timeout)` 收集各分片对每条查询的候选命中，并按查询索引 `q_idx` 聚合到 `merged_per_query`。
* **Gather**：对每条查询单独排序（`IP` 模式分数越高越靠前，`L2` 模式距离越小越靠前）并截取前 `top_k` 条，返回二维结果列表（外层对应查询批次，内层对应单条查询的 Top-K 命中）。



---

### 3. Flask 接口与本地运行入口（`create_app`、`main`）

* **`create_app`**：提供 `/health` 健康检查、`/add_texts` 批量编码并分片入库、`/search` 批量查询编码与分布式检索三个 HTTP 接口，并对非空列表及正整数 `top_k` 做了基础参数校验。
* **`main`**：初始化 4 个分片的 `DistributedSemanticCluster`，写入 4 条示例文档，针对 `"分布式语义向量检索"` 执行 Top-3 分布式检索并打印各命中结果的 `doc_id`、`shard_id`、`score` 与 `text`；如需对外提供 HTTP 服务，取消末尾 `create_app` 与 `app.run` 的注释即可启动。
---
### 4. 运行结果
<img width="964" height="116" alt="d3c80318-a53a-4b09-961f-241da70ac357" src="https://github.com/user-attachments/assets/38ab5e97-6287-4370-9f34-911c91c2abc9" />
