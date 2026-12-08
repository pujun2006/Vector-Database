Batch insertion of vectors.py这段代码实现了基于 `pymilvus` ORM 接口的**向量分批写入（Batch Insert）**、索引构建、内存加载、向量相似性检索以及实验环境清理的完整闭环。

---

### 一、 核心流程与阶段拆解

1. **连接与幂等清理（第 1 步）**
* 通过 `connections.connect()` 连接本地或集群入口（`127.0.0.1:19530`）。
* 若已存在 `bulk_insert_example`，先执行 `utility.drop_collection()` 删除，防止旧 Schema 或残留数据影响实验复现。


2. **定义 Schema 与创建集合（第 2—3 步）**
* 定义主键 `id`（`INT64`，外部传入，关闭 `auto_id`）与 128 维 `FLOAT_VECTOR` 字段 `embedding`。
* 实例化 `Collection` 完成集合创建。


3. **向量 L2 归一化预处理（第 4 步）**
* `preprocess_vectors()` 将向量转换为 `float32` 数组，计算每行向量的欧氏范数（`np.linalg.norm`），并用 `np.maximum(norms, 1e-12)` 做下限保护，避免零向量或极小范数向量导致除零或 `NaN`。
* 归一化后的向量模长为 `1`（单位向量），若后续改用内积（`IP`）或余弦相似度度量，几何关系会更加直接。


4. **模拟数据生成与分批写入（第 5—6 步）**
* 使用 `np.random.default_rng(42)` 生成固定种子的 `10000 × 128` 向量。
* 设定 `batch_size = 1000`，按 `[start:end]` 切片分 10 批调用 `collection.insert([batch_ids, batch_vectors])`，并累计 `res.insert_count` 打印写入进度。分批写入可避免单次请求 payload 过大造成的网络超时或内存峰值。


5. **刷盘与持久化统计核查（第 7 步）**
* 调用 `collection.flush()` 将内存缓冲的增量数据落盘为历史段（Sealed Segment），随后通过 `collection.num_entities` 查看已持久化实体总数（预期为 `10000`）。


6. **创建索引并等待完成（第 8 步）**
* 为 `embedding` 字段创建 `IVF_FLAT` 索引（`metric_type="L2"`、`nlist=128`），并通过 `utility.wait_for_index_building_complete()` 阻塞等待后台建索完成。


7. **加载集合与相似性检索（第 9—10 步）**
* 调用 `collection.load()` 与 `utility.wait_for_loading_complete()` 将集合与索引加载至查询内存。
* 生成 1 条查询向量并同样经过 `preprocess_vectors()` 归一化，调用 `collection.search()` 在 `nprobe=10` 参数下返回 Top-5 相似结果（`search_results[0]` 对应第 1 条查询向量的 `Hits`）。


8. **释放内存、删表与断开连接（第 11 步）**
* 按 `release()` → `utility.drop_collection()` → `disconnect()` 清理查询内存占用、删除测试集合并关闭连接。



---

### 二、 关键参数与工程细节

| 模块 / 参数 | 作用 | 工程实践说明 |
| --- | --- | --- |
| `batch_size=1000` | 控制单次 `insert()` 的条数 | 128 维 `float32` 单条约 512 字节，1000 条约 0.5 MB；维度更高或带大标量字段时，需结合网络包大小与超时时间调整批次。 |
| `preprocess_vectors` | 向量归一化与防除零 | 建库向量与查询向量必须采用**完全一致**的预处理逻辑，否则距离或相似度排序会出现偏差。 |
| `collection.flush()` | 触发增量数据持久化落盘 | 适合测试或批量写入后立即核查落盘计数；高频在线写入时频繁调用会产生过多小段，应交由系统自动管理或后台合并。 |
| `IVF_FLAT` + `nlist` / `nprobe` | 倒排聚类索引参数 | `nlist` 决定聚类桶数，`nprobe` 决定检索时搜索的桶数；增大 `nprobe` 提升召回率但增加查询耗时。 |

* **清理提醒**：脚本末尾会直接删除 `bulk_insert_example` 集合；如需保留数据做进一步查询调优，可注释掉 `utility.drop_collection(COLLECTION_NAME)`。
---
### 三、 运行结果
<img width="659" height="396" alt="c1ed9bba-02cd-4bb3-a730-3d333c96e403" src="https://github.com/user-attachments/assets/59a35776-e995-46f9-9212-f40ad9aea6d1" />
<img width="544" height="606" alt="25647b6f-fe51-4836-9699-e7e16c809a7e" src="https://github.com/user-attachments/assets/d61bcf4a-73b1-43ec-9d2c-6d8f24895b75" />

