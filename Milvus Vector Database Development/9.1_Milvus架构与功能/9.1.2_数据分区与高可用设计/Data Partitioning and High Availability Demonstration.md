Data Partitioning and High Availability Demonstration.py代码通过 `pymilvus` ORM 接口演示了**逻辑分区（Partition）的创建、分数据写入、指定分区检索（Partition Pruning）**，以及**读副本数（`replica_number`）、一致性级别（`consistency_level`）与查询段状态**等与高可用（HA）相关的客户端配置和观测点。

---

## 一、 核心执行流程拆解

1. **连接与幂等清理（第 1 步）**
* 通过 `connections.connect()` 连接 `127.0.0.1:19530`（单机或分布式集群的 Proxy 入口）。
* 若已存在 `partition_example`，先调用 `utility.drop_collection()` 删除，确保脚本可重复运行。


2. **定义 Schema 与创建集合（第 2 步）**
* 定义主键 `id`（`INT64`，外部传入）与 128 维 `FLOAT_VECTOR` 字段 `vector`。
* 设置 `shards_num=2`，用于划分逻辑分片，控制写吞吐分摊与查询并行度。


3. **创建逻辑分区（第 3 步）**
* 通过 `Partition(collection, "partition_1")` 和 `Partition(collection, "partition_2")` 建立两个逻辑分区，随后通过 `collection.partitions` 查看现有分区列表。


4. **按分区插入隔离数据（第 4 步）**
* 使用固定种子的 `np.random.default_rng(42)` 生成两组 `float32` 向量：`partition_1` 写入 `id` 范围 `0..999`，`partition_2` 写入 `id` 范围 `1000..1999`。
* 写入时直接调用 `partition1.insert(...)` 与 `partition2.insert(...)`，将数据路由进对应分区。


5. **构建索引并等待完成（第 5 步）**
* 为 `vector` 字段创建 `IVF_FLAT` 索引（`metric_type="L2"`、`nlist=128`），并调用 `utility.wait_for_index_building_complete()` 等待后台建索结束。


6. **加载集合与高可用参数配置（第 6 步）**
* 调用 `collection.load(replica_number=1)` 将集合载入查询节点内存；`utility.wait_for_loading_complete()` 阻塞至加载完成。
* 注释指出了 `replica_number` 的使用边界：在具备多个 Query Node 的分布式集群中可提升读副本数以增强读并发与单点容错；在单机部署中通常仅支持 `1` 副本，设过高会报错。


7. **指定分区检索与结果遍历（第 7 步）**
* `search()` 传入 `partition_names=["partition_1"]`，只检索 `partition_1` 中的数据（命中结果的 `id` 应全部落在 `0..999` 区间内，体现分区裁剪效果）。
* `consistency_level="Session"` 控制读写一致性级别；遍历时采用两层循环：外层 `enumerate(results)` 遍历每个查询向量的 `Hits`，内层 `for hit in hits:` 读取单条命中的 `id` 与 `distance`。


8. **查询段信息与资源清理（第 8—9 步）**
* `utility.get_query_segment_info()` 查看当前已加载查询段（Segment）的状态与分布信息。
* 最后按 `release()` → `drop()` → `disconnect()` 释放内存、删除测试集合并断开连接。



---

## 二、 关键参数与能力边界

| 代码要素 | 作用 | 实践与边界说明 |
| --- | --- | --- |
| `Partition` + `partition_names` | 逻辑分区隔离与查询裁剪 | 适合按租户、时间或业务类别划分数据；只查目标分区可减少向量计算量与内存加载范围。 |
| `shards_num=2` | 控制写路由与并行度 | 单个 Shard 会跨多个 Partition 存在；分片数需结合数据规模与节点数合理设置，避免小段过多。 |
| `replica_number` | 设置查询读副本数量 | 依赖多 Query Node 集群环境；单机版无法通过增加副本实现多节点容灾。 |
| `consistency_level` | 平衡可见性与延迟 | 可选 `"Strong"`、`"Session"`、`"Bounded"`、`"Eventually"`；高可用切换或强读校验场景需留意一致性与延迟权衡。 |
| `get_query_segment_info()` | 观测已加载段状态 | 可辅助确认数据与分片是否已进入查询层，但无法直接展示集群内部 RPC 通信与节点宕机接管过程。 |

* **清理提示**：脚本末尾会直接执行 `collection.drop()` 删除测试集合；若希望保留数据做后续查询对比，可注释掉 `collection.drop()`。
---
## 三、 运行结果
<img width="640" height="499" alt="b2bceac7-7b1c-41e9-a562-8e4ecadda572" src="https://github.com/user-attachments/assets/a6753ef2-1a09-4f96-9bdb-b0b789a2ce1f" />
<img width="558" height="480" alt="90b1a64b-b679-413d-b337-dd97c1fa438e" src="https://github.com/user-attachments/assets/b3296a1a-003e-4b43-8847-657b22259c95" />

