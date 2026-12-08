Semantic Vector Retrieval and Keyword Filtering.py代码实现了一个**结合稠密语义向量、稀疏关键词向量与标量元数据过滤的 Milvus 混合检索示例**，整体链路为：**连接服务 $\rightarrow$ 创建多字段集合 $\rightarrow$ 生成语义/关键词特征 $\rightarrow$ 写入落盘并建双索引 $\rightarrow$ 构造过滤条件与多路检索请求 $\rightarrow$ RRF 融合排序输出**。

---

### 1. 服务连接与混合集合结构（`connect_to_milvus`、`get_or_create_hybrid_collection`）

* **`connect_to_milvus`**：使用 `connections.connect(alias=alias, host=host, port=port)` 建立客户端连接，默认指向本地 `19530` 端口。
* **`get_or_create_hybrid_collection`**：
* 根据 `utility.has_collection(collection_name)` 判断集合是否存在：若 `recreate=True` 会先调用 `utility.drop_collection` 删除旧集合；若存在且 `recreate=False` 则直接复用。
* 通过 `FieldSchema` 定义六类字段：`id`（自增 `INT64` 主键）、`doc_text`（文档正文 `VARCHAR`）、`category`（分类标量 `VARCHAR`）、`timestamp`（时间戳 `INT64`）、`dense_embedding`（`FLOAT_VECTOR`，维度 `dim`，承载语义向量）以及 `sparse_keywords`（`SPARSE_FLOAT_VECTOR`，承载稀疏关键词权重，格式为 `{维度ID: 权重}`）。



---

### 2. 语义与关键词特征构造（`build_semantic_and_keyword_features`）

* **稠密语义向量（`dense_vecs`）**：为演示语义聚类效果，对命中预设主题词（如“向量”“检索”“语义”“过滤”“索引”）的词元叠加对应主题锚点向量并加入少量随机噪声，最后沿行做 L2 归一化得到 `float32` 向量（实际生产中通常由 BGE、E5 等 Embedding 模型直接编码生成）。
* **稀疏关键词向量（`sparse_vecs`）**：对文本提取词元后统计词频（TF），通过取模哈希将词项映射到稀疏维度 ID，并用 `1.0 + math.log(v)` 做对数平滑（实际生产中可替换为 SPLADE 输出、BM25 权重或分词词项映射）。

---

### 3. 数据落盘与双路索引构建（`insert_flush_and_index`）

* **写入与落盘**：按非自增字段顺序组装 `entities` 调用 `collection.insert(entities)` 写入数据，并立即调用 `collection.flush()` 强制将缓冲区数据持久化为 Segment。
* **分别建立索引**：
* 为 `dense_embedding` 创建 `dense_idx`（`IVF_FLAT` + `IP` 内积度量，设置 `nlist=64`）。
* 为 `sparse_keywords` 创建 `sparse_idx`（`SPARSE_INVERTED_INDEX` + `IP` 内积度量），适配稀疏向量的高维稀疏倒排检索。



---

### 4. 标量过滤与 RRF 混合检索（`build_filter_expr`、`hybrid_search_with_metadata`、`main`）

* **`build_filter_expr`**：把 `categories` 拼成 `category in ["tech", ...]`，把 `time_range` 拼成 `timestamp >= start and timestamp <= end`，多条件之间用 `and` 连接，生成合法的 Milvus 标量过滤表达式 `expr`。
* **`hybrid_search_with_metadata`**：
* 检索前先执行 `collection.load()` 将集合与索引加载到内存。
* 分别构造稠密检索请求 `AnnSearchRequest(..., anns_field="dense_embedding", expr=expr)` 与稀疏检索请求 `AnnSearchRequest(..., anns_field="sparse_keywords", expr=expr)`，使两路召回都在同一标量过滤范围内执行，各自召回 `top_k * 2` 条候选。
* 调用 `collection.hybrid_search(reqs=[dense_req, sparse_req], rerank=RRFRanker(k=60), limit=top_k, output_fields=["doc_text", "category", "timestamp"])`，利用倒数排序融合（RRF）合并两路排名的分数量纲差异，输出最终 Top-K 结果与关联元数据。


* **`main` 串联演示**：准备 5 条带分类与时间戳的示例文档，完成建库、落盘、建双索引后，针对查询词 `"语义向量检索与索引过滤"` 在 `category == "tech"` 且时间落在 `[1700000000, 1700000600]` 范围内的文档中执行 Top-3 混合检索。
---
### 5. 运行结果
<img width="1138" height="120" alt="b90e6d86-811c-401d-a637-8fed48da4017" src="https://github.com/user-attachments/assets/ca89ca53-1857-4be5-8c75-a09ea4c48b39" />
