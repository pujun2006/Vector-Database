Creation and Comparative Analysis of Different Index Types in Milvus.py代码构建了一个针对 **FLAT**、**IVF_FLAT**、**HNSW** 与 **IVF_PQ** 四种向量索引的横向对比基准测试：在相同的数据集与查询向量下，为每种索引单独建库、建索并加载，测量**建索耗时**、**平均检索延迟**、**与 `FLAT` 精确结果的 Top-K 重合率**以及**首条命中距离**。

---

## 一、 核心结构与对比设计

1. **公平对照基准（第 1 步）**
* 使用固定种子的 `np.random.default_rng(42)` 生成 `10000 × 128` 的 `float32` 向量库与单条 `query_vector`。
* 每次循环为当前索引创建独立集合（`idx_cmp_<index>`），避免对同一字段反复 `create_index()` 覆盖前一次索引，从而保证每种索引的建索与检索指标互不干扰。


2. **索引与检索参数配置（第 2 步）**
* **FLAT**：精确暴力比对基准，检索阶段无需额外近似参数。
* **IVF_FLAT**：聚类分桶 `nlist=128`，检索时探测 `nprobe=10` 个最近桶。
* **HNSW**：构图参数 `M=16`（最大出边/连接度）、`efConstruction=200`（建图候选集宽度），检索时设置搜索宽度 `ef=32`。
* **IVF_PQ**：聚类桶 `nlist=128` 结合乘积量化子空间数 `m=16`、每子空间编码位数 `nbits=8`，检索时探测 `nprobe=16` 个桶。


3. **集合准备、建索计时与内存加载（第 3 步 `create_and_load_collection`）**
* Schema 采用 `auto_id=True` 主键，因此 `col.insert([vectors])` 仅需传入非主键向量列；随后 `col.flush()` 促使数据落盘成段。
* 使用 `time.perf_counter()` 包裹 `col.create_index()` 与 `utility.wait_for_index_building_complete()`，精确统计从提交建索到后台构建完成的耗时（含等待时间）。
* 调用 `col.load()` 与 `utility.wait_for_loading_complete()` 将索引与数据载入查询节点内存，确保后续测量的是已加载状态下的检索耗时。


4. **预热、多次测延迟与 Top-K 重合率计算（第 4 步）**
* 先执行一次预热 `search()`，减少首次调用带来的冷启动或缓存初始化干扰，随后连续执行 `runs = 10` 次并求平均毫秒延迟（`avg_latency_ms`）。
* 以 `FLAT` 命中的 `id` 集合 `exact_ids` 作为精确参考，计算各近似索引 `hit_ids` 与 `exact_ids` 的交集比例（`overlap_at_k`），直观反映近似检索对精确 Top-K 的保留程度，同时记录 `Top1 Dist`。


5. **汇总输出与异常安全清理（第 5 步 `try ... finally`）**
* 每轮测试结束后立即 `release()` 并 `drop_collection()`，及时释放内存与存储；`finally` 块兜底清理可能残留的测试集合并断开连接，即使中途报错也不会遗留脏数据。



---

## 二、 关键细节与观察要点

| 模块 / 指标 | 含义 | 实践与解读提示 |
| --- | --- | --- |
| `build_s` | 建索总耗时（秒） | 包含客户端请求、服务端调度、建索计算与轮询等待；图索引与量化索引建索开销通常高于 `FLAT`。 |
| `AvgSearch(ms)` | 平均单次检索延迟 | 1 万条 128 维数据下整体耗时极短，适合验证流程；数据量扩大或维度升高时，延迟与参数（`nprobe`、`ef`）的关系会更明显。 |
| `TopK Overlap` | 与 `FLAT` 的 Top-K 重合率 | 反映近似召回效果；调大 `nprobe` 或 `ef` 通常可提升重叠率，但会增加检索耗时。 |
| `Top1 Dist` | 首条命中向量距离 | `IVF_PQ` 因乘积量化存在压缩误差，距离值与原始 `L2` 距离相比可能略有偏移。 |

* **基准评估建议**：随机均匀分布向量在各簇与图结构中的几何特性与真实语义嵌入不同；做正式选型压测时，建议增大向量规模并替换为真实业务向量与多条查询集。
---
## 三、 运行结果
<img width="424" height="155" alt="1da6f9da-2a05-461c-8074-5484f3204973" src="https://github.com/user-attachments/assets/3dcf6957-ef7c-4260-8755-3f137f9d41fe" />
<img width="649" height="719" alt="9fe82d67-4d9d-49ee-9960-e6b28dcff613" src="https://github.com/user-attachments/assets/1c18a34e-32f2-493e-b46f-75ad42d8670c" />

