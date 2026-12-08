Milvus Vector Index Construction.py代码基于 `pymilvus` 实现了一个**带元数据过滤与向量索引的 Milvus 建库、落盘、建索引及相似检索流程**，核心链路是：**建立连接 $\rightarrow$ 定义/重建集合 $\rightarrow$ 写入并 `flush()` 落盘 $\rightarrow$ 构建向量索引 $\rightarrow$ `load()` 加载到内存并执行 `search()**`。

---

### 1. 连接与集合结构管理（`connect_to_milvus`、`get_or_create_collection`）

* **`connect_to_milvus`**：通过 `connections.connect(alias=alias, host=host, port=port)` 建立与 Milvus 服务的客户端连接，默认连接本地 `19530` 端口。
* **`get_or_create_collection`**：
* 先用 `utility.has_collection(collection_name)` 判断同名集合是否已存在：若 `recreate=True` 则先调用 `utility.drop_collection` 删除旧集合；若存在且 `recreate=False` 则直接复用已有集合。
* 新建时通过 `FieldSchema` 定义四个字段：`id`（自增 `INT64` 主键）、`doc_id`（文档编号 `VARCHAR`）、`category`（类别标签 `VARCHAR`，用于属性过滤）和 `embedding`（`FLOAT_VECTOR`，维度为 `dim`），再封装进 `CollectionSchema` 创建集合并设定 `consistency_level`（默认 `"Bounded"`，在一致性与查询延迟之间折中）。



---

### 2. 数据生成、写入落盘与建索引（`generate_normalized_vectors`、`insert_and_flush`、`build_vector_index`）

* **`generate_normalized_vectors`**：用 `np.random.default_rng(seed)` 生成 `float32` 正态分布向量并按行做 L2 归一化。当向量模长接近 `1` 时，内积（`IP`）距离计算在数值上等价于余弦相似度。
* **`insert_and_flush`**：
* 自动生成 `doc_id` 并按预设类别循环分配 `category`。
* 按非自增字段顺序组装 `entities = [doc_ids, categories, vectors.tolist()]`，调用 `collection.insert(entities)` 写入数据。
* 紧接着调用 `collection.flush()` 强制将缓冲数据落盘生成持久化段（Segment），确保后续建索引基于完整落盘数据执行。


* **`build_vector_index`**：
* 检查是否已存在名为 `"vec_index"` 的索引，避免重复创建。
* 配置 `index_type="IVF_FLAT"`、`metric_type=metric_type`（如 `"IP"`）与 `params={"nlist": nlist}`，调用 `collection.create_index(...)` 为 `embedding` 字段建立倒排聚类索引。



---

### 3. 内存加载与过滤检索（`search_vectors`、`main`）

* **`search_vectors`**：
* 检索前先调用 `collection.load()`，将集合数据与索引加载至查询节点内存。
* 设置 `search_params = {"metric_type": metric_type, "params": {"nprobe": nprobe}}`，控制检索时探测的聚类桶数量（`nprobe` 越大召回率越高、耗时越长）。
* 调用 `collection.search(...)` 传入查询向量列表、目标向量字段 `anns_field="embedding"`、返回条数 `limit=top_k`、标量过滤表达式 `expr` 以及需回传的字段 `output_fields=["doc_id", "category"]`，最后遍历打印每条查询的排名、主键、业务字段与相似度得分。


* **`main` 串联流程**：在 `semantic_docs_demo` 集合上生成 `2000` 条 `128` 维向量完成建库、落盘与建索引；随后对前两条库向量叠加轻微高斯噪声并重新归一化，构造独立查询向量，结合 `expr='category == "tech"'` 验证类别过滤下的 Top-5 检索结果。
---
### 4. 运行结果
<img width="815" height="360" alt="a4b45f14-ef18-4610-8bf5-cb04bd5fa2b9" src="https://github.com/user-attachments/assets/5e2c4c04-7198-4aeb-a713-5ebcf88334e1" />
