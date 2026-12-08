Multi-dimensional semantic search.py代码实现了一个**结合多维度标量属性过滤与语义向量检索的 Milvus 检索示例**，整体链路为：**连接服务 $\rightarrow$ 创建多维 Schema 集合 $\rightarrow$ 生成语义聚类商品与多维属性 $\rightarrow$ 写入落盘并建索引 $\rightarrow$ 构造多条件布尔过滤表达式 $\rightarrow$ 内存加载后执行带字段回传的向量检索**。

---

### 1. 服务连接与多维集合定义（`connect_to_milvus`、`get_or_create_multidimensional_collection`）

* **`connect_to_milvus`**：调用 `connections.connect(alias=alias, host=host, port=port)` 建立与 Milvus 服务的连接，默认连接本机 `19530` 端口。
* **`get_or_create_multidimensional_collection`**：
* 通过 `utility.has_collection(collection_name)` 检查目标集合是否已存在；当 `recreate=True` 时先调用 `utility.drop_collection` 清理旧集合，避免重复建库冲突。
* 在 `FieldSchema` 中组合了主键 `id`（自增 `INT64`）、商品名称 `item_name`（`VARCHAR`）、分类标签 `category`（`VARCHAR`）、价格 `price`（`FLOAT`）、评分 `rating`（`FLOAT`）以及语义向量 `embedding`（`FLOAT_VECTOR`，维度 `dim`），再封装进 `CollectionSchema` 创建集合。



---

### 2. 多维语义数据构造、落盘与建索引（`generate_semantic_items`、`insert_flush_and_index`）

* **`generate_semantic_items`**：
* 按 `["electronics", "fashion", "books"]` 三类物品构造各自归一化后的语义中心向量，再为每条样本叠加高斯噪声并重新归一化，模拟同类商品在向量空间中的聚集特征（实际业务中可替换为文本/多模态 Embedding 模型编码）。
* 同步生成 `item_name`、轮替分配的 `category`，以及随机分布的 `price`（`20.0` 到 `999.0`）和 `rating`（`2.5` 到 `5.0`）。


* **`insert_flush_and_index`**：
* 按非自增字段顺序组装 `entities` 调用 `collection.insert(entities)` 写入记录，随后立即调用 `collection.flush()` 强制将缓冲区数据持久化为 Segment。
* 检查 `"embedding_idx"` 是否已存在；若不存在，则为 `embedding` 字段创建 `IVF_FLAT` 索引（配置 `metric_type` 与 `nlist=64`）。



---

### 3. 多维布尔过滤表达式与检索执行（`build_filter_expr`、`search_with_multiple_filters`、`main`）

* **`build_filter_expr`**：
* 针对 `category` 生成等值匹配条件（并对双引号做转义）；针对 `price_range` 生成闭区间条件 `price >= low and price <= high`；针对 `min_rating` 生成阈值条件 `rating >= min_rating`。
* 多项条件通过 `" and "` 拼接为完整的标量过滤表达式 `expr`；当没有任何筛选条件时返回 `None`。


* **`search_with_multiple_filters`**：
* 检索前显式调用 `collection.load()` 将集合数据与索引加载到查询节点内存。
* 在 `collection.search(...)` 中传入归一化后的查询向量列表、向量字段 `anns_field="embedding"`、检索参数 `{"metric_type": metric_type, "params": {"nprobe": nprobe}}`、`limit=top_k`、过滤表达式 `expr=expr_query`，并通过 `output_fields=["item_name", "category", "price", "rating"]` 指定回传字段，最后逐条打印排名、ID、相似度得分及多维属性。


* **`main` 串联演示**：在 `multidimensional_semantic_search` 集合中写入 `1500` 条 `128` 维样本并建立索引后，对前两条向量叠加轻微噪声并重新归一化构造查询向量，在 `category == "electronics"`、`price` 介于 `100.0` 至 `600.0` 且 `rating >= 4.0` 的约束下执行 Top-5 检索。
---
### 4. 运行结果
<img width="1460" height="160" alt="c904b3f3-11f6-4e14-86fb-576c5ac7685a" src="https://github.com/user-attachments/assets/d0937fdd-726c-40c6-b837-3b8e509790a5" />
