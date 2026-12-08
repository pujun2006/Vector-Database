Parallel Optimization and Index Updates.py代码基于 `pymilvus` ORM 演示了**多副本/多分片路由下的多线程并发检索**、**增量写入与删除后的动态维护**，以及通过 `collection.compact()` 与状态轮询触发段合并/清理（Compaction）并验证已删除主键不再被命中的完整流程。

---

### 一、 核心流程与阶段拆解

1. **连接、清理与多片集合创建（第 1—2 步）**
* 通过 `connections.connect()` 连接服务入口（`127.0.0.1:19530`），若存在同名集合 `parallel_optimization` 则先删除，保证可重复运行。
* 定义 `auto_id=True` 的 `INT64` 主键 `id` 与 128 维 `FLOAT_VECTOR` 字段 `embedding`，并设置 `shards_num=2` 为写入分片与查询并发提供多路路由基础。


2. **初始数据写入、建索与加载内存（第 3—5 步）**
* 生成 `10000 × 128` 的 `float32` 向量并插入集合，调用 `collection.flush()` 将缓冲数据刷盘成段。
* 创建 `IVF_FLAT` 索引（`L2` 度量、`nlist=128`），用 `utility.wait_for_index_building_complete()` 等待后台建索完成，随后执行 `collection.load()` 与 `utility.wait_for_loading_complete()` 将集合加载进查询内存。


3. **线程安全的并发检索压测函数（第 6 步 `run_concurrent_search`）**
* 启动 `num_threads=5` 个工作线程，每个线程循环执行 `rounds=3` 轮批量向量检索（每次 `5` 条查询向量、`nprobe=10`、`limit=5`、`consistency_level="Session"`）。
* 使用 `threading.Lock()`（`print_lock` 与 `results_lock`）保护控制台输出与共享统计列表，避免多线程日志交错或竞争写入；最终计算总墙钟耗时下的 **QPS** 与单次检索平均延迟（`avg_latency_ms`）。


4. **更新前并发基线与增量写入（第 7 步）**
* 先运行第一阶段并发检索获得基线指标 `stats_before`。
* 随后插入 `5000` 条新向量并 `flush()`，再调用 `utility.wait_for_index_building_complete()` 确保新增数据段完成索引构建。


5. **查出真实主键删除并触发 Compaction（第 8 步）**
* 因为 `auto_id=True` 由服务端生成主键，脚本先用 `collection.query(expr="id >= 0", output_fields=["id"], limit=1000, consistency_level="Strong")` 取出实际存在的 `id`，截取前 `500` 个构造 `id in [...]` 执行 `collection.delete(expr)` 并 `flush()`。
* 调用 `collection.compact()` 触发段合并与已删除数据清理，并轮询 `collection.get_compaction_state()`（状态码 `2` 表示完成）及 `utility.wait_for_index_building_complete()`，让数据段与索引维护趋于稳定。


6. **更新后并发检索校验与资源清理（第 9—10 步）**
* 执行第二阶段并发检索 `stats_after`，对比 QPS 与平均延迟，并检查 `sample_ids` 中是否包含已删除 ID（`leaked_deleted_ids` 应为空列表 `[]`）。
* 最后按 `release()` → `drop_collection()` → `disconnect()` 释放内存、删除集合并关闭连接。



---

### 二、 关键细节与观察要点

| 模块 / 写法 | 作用 | 工程实践说明 |
| --- | --- | --- |
| `shards_num=2` + 多线程检索 | 提升并发吞吐与并行度 | 单机或小数据量下多线程主要是测客户端并发与服务端吞吐；分布式多分片/多副本环境下并行收益更明显。 |
| `query` 获取真实 `id` 再 `delete` | 避免误删不存在的自动主键 | `auto_id=True` 时千万不要硬编码 `range(1000)`；先查真实主键更稳妥。 |
| `collection.compact()` + 状态轮询 | 合并零散段并回收已删除空间 | 删除在底层先记删除标记，压缩合并后段结构更规整；部分较新 `pymilvus` 版本对 ORM 层 `compact()` 可能有弃用提示，生产中可关注对应客户端版本接口。 |
| `leaked_deleted_ids` 检查 | 验证删除可见性 | 结合 `flush()` 与 `Strong` 一致性读取可确保删除生效，检索结果不再返回已删主键。 |

---
### 三、 运行结果
<img width="1396" height="199" alt="0ec19a6b-9ceb-464d-b184-8ef765f8398f" src="https://github.com/user-attachments/assets/0ce90dac-bcb3-4660-853e-8fec9065dcae" />
<img width="1415" height="195" alt="b22bd024-b49a-45e7-a01f-de99a82f44c5" src="https://github.com/user-attachments/assets/c654abbe-9a2b-45ec-b3b8-072e4ff89d85" />

