Complex conditional queries.py代码通过 `pymilvus` ORM 接口展示了 Milvus 的**多字段 Schema 设计、带区分度数据的批量写入、向量索引构建与内存加载、标量与向量混合检索（`search` + `expr`）以及纯标量过滤查询（`query`）**。

---

### 一、 分段流程解析

1. **连接与幂等清理（第 1 步）**
* `connections.connect()` 建立到本地 Milvus 服务（`127.0.0.1:19530`）的连接。
* 若已存在 `complex_query_example`，先调用 `utility.drop_collection()` 删除，避免旧集合字段结构与新脚本不一致导致报错。


2. **多字段 Schema 与集合创建（第 2 步）**
* 定义四个字段：`id`（`INT64` 主键）、`category`（`VARCHAR`，最大长度 20）、`score`（`FLOAT` 数值字段）以及 `embedding`（128 维 `FLOAT_VECTOR`）。
* 相比纯向量示例，加入类别与数值字段后，才具备做多条件组合过滤的基础。


3. **构造有区分度的模拟数据并写入（第 3 步）**
* 遍历 `category_A`、`category_B`、`category_C`（`cat_idx` 为 `0, 1, 2`），每类生成 1000 条记录（共 3000 条）。
* 关键设计在于 `scores = rng.random(...) * 100.0 + cat_idx * 10.0`：不同类别的 `score` 分布区间错开，方便在组合过滤时直观观察过滤效果；最后通过 `np.vstack(all_vectors)` 合并向量矩阵并调用 `collection.insert(...)` 与 `collection.flush()` 完成写入与落盘。


4. **创建向量索引与加载到内存（第 4—5 步）**
* 为 `embedding` 创建 `IVF_FLAT` 索引（`L2` 度量、`nlist=128`），并用 `utility.wait_for_index_building_complete()` 等待后台建索完成。
* 调用 `collection.load()` 与 `utility.wait_for_loading_complete()` 将集合及索引载入查询内存——这是执行 `search()` 和 `query()` 的前提。


5. **混合检索：标量组合过滤 + 向量相似性检索（第 6 步）**
* `complex_expr = '(category in ["category_A", "category_B"]) and (score >= 20.0 and score <= 80.0)'` 将字符串集合匹配（`in`）、闭区间范围判断（`>=` / `<=`）与逻辑与（`and`）组合在一起。
* `collection.search()` 在满足标量条件的候选数据中计算与 `query_vector` 的向量距离，返回 Top-5（`limit=5`），并通过 `output_fields=["category", "score"]` 带回标量字段值，遍历时通过 `hit.entity.get(...)` 读取。


6. **纯标量查询与资源清理（第 7—8 步）**
* `collection.query(expr='category == "category_A" and score > 90.0', ...)` 不依赖查询向量，直接按标量条件过滤符合条件的记录，适合属性筛选或精确条件查明细。
* 最后按 `release()` → `utility.drop_collection()` → `disconnect()` 释放内存、删除集合并断开连接。



---

### 二、 核心接口与参数对照

| 接口 / 写法 | 作用 | 关键细节与注意点 |
| --- | --- | --- |
| `search(..., expr=..., output_fields=...)` | 向量检索 + 标量过滤 + 返回字段投影 | `expr` 为字符串表达式，支持 `and`、`or`、`not`、`in`、`==`、`!=`、`>`、`>=`、`<`、`<=` 等组合。 |
| `hit.entity.get("score")` | 从单条检索命中结果读取标量字段 | 只有出现在 `output_fields` 中的字段才能通过 `hit.entity.get(...)` 获取。 |
| `query(expr=..., output_fields=..., limit=...)` | 按标量条件检索记录 | 适合纯粹按属性条件过滤；数据量较大时需注意 `limit` 与分页控制。 |
| `utility.wait_for_index_building_complete` | 等待异步建索结束 | 仅传 `collection_name`，避免因索引尚未就绪导致后续加载或性能异常。 |

* **保留数据提示**：脚本末尾会直接删除 `complex_query_example`；若想手动调整 `complex_expr` 或 `scalar_expr` 反复测试不同过滤条件，可先注释掉 `utility.drop_collection(COLLECTION_NAME)`。
---
### 三、 运行结果
<img width="1260" height="350" alt="520ee53e-bf0a-457c-a1e0-119ad4242a33" src="https://github.com/user-attachments/assets/f5884605-cf44-4196-ac91-36f187c6ac49" />
