Index Structure Construction and Querying.py代码实现了一个**FAISS 三类核心索引（Flat、IVF、HNSW）的构建与检索基准测试脚本**。它在 10,000 条 128 维随机向量上，分别统计了**建索引耗时**与**批量查询平均延迟**，并以精确检索（`Flat`）为基准计算近似索引（`IVF`、`HNSW`）的 `Recall@K`。

如图所示，不同索引在召回率与查询延迟之间存在明显权衡：**Flat** 拥有 100% 召回率但延迟最高，**IVF-Flat** 与 **HNSW** 则通过近似搜索显著降低查询耗时，同时保持高召回率。

---

### 一、 核心辅助函数解析

1. **`recall_at_k(ground_truth_indices, approx_indices)`（召回率评估）**
* 将 `Flat` 检索出的精确近邻集合视为真值（`gt_set`），逐条查询计算近似索引结果（`pred_set`）与真值的交集占比，最后取均值。
* 过滤掉 `-1` 占位索引，避免索引不足 `K` 或未命中槽位干扰统计。


2. **`benchmark_search_ms(index, queries, k, repeats=50)`（稳定延迟测量）**
* 先执行一次 `index.search(queries, k)` 预热，减少首次调用缓存或线程初始化抖动。
* 使用 `time.perf_counter()` 统计 `repeats`（默认 50）次批量检索的总耗时并折算为**单次批量查询平均耗时（毫秒）**。



---

### 二、 三种索引的构建与检索流程

| 索引阶段 | Flat（`IndexFlatL2`） | IVF（`IndexIVFFlat`） | HNSW（`IndexHNSWFlat`） |
| --- | --- | --- | --- |
| **初始化** | `faiss.IndexFlatL2(dimension)` | 传入量化器 `quantizer` 与聚类桶数 `nlist=100`，指定 `METRIC_L2` | 传入维度与最大连接数 `M=32`，指定 `METRIC_L2` |
| **建索引过程** | 仅执行 `add(data)` 存入原始向量，无训练阶段 | 先 `train(data)` 学习 `nlist` 个质心，再 `add(data)` 分配向量到对应倒排桶 | 设置 `efConstruction=80`，调用 `add(data)` 逐点插入多层图并建边 |
| **检索参数控制** | 全量比对，无近似搜索参数 | 设置 `ivf_index.nprobe = 10` 控制检索时扫描的桶数 | 设置 `hnsw_index.hnsw.efSearch = 64` 控制查询时动态候选队列宽度 |
| **输出指标** | `is_trained`、`ntotal`、建库耗时、查询耗时、Top-K 索引 | 额外输出 `nlist`、`nprobe` 以及相对 `Flat` 的 `Recall@5` | 额外输出 `M`、`efConstruction`、`efSearch` 以及相对 `Flat` 的 `Recall@5` |

---

### 三、 关键实现细节与使用提示

* **数据准备规范：** 使用 `np.random.default_rng(42)` 生成可复现的 `float32` 数组，并通过 `np.ascontiguousarray` 保证 C 连续内存布局；采用 `num_queries = 20` 的批量查询比单条查询更稳定。
* **建索引与检索分离计时：** `t_build_start` 仅包裹初始化与建库（含 `train` 和 `add`），`benchmark_search_ms` 专门测 `search` 延迟，避免将一次性建库成本混入在线查询延迟。
* **参数调优方向：**
* 在 `IVF` 中增大 `nprobe` 会提升 `Recall@K`，但增加桶内距离计算量与查询耗时；增大 `nlist` 会减少单桶向量数，但增加训练耗时与质心比对成本。
* 在 `HNSW` 中增大 `M` 和 `efConstruction` 会提升图质量与召回上限，但显著增加建图时间和内存占用；增大 `efSearch` 则在查询期换取更高召回。


* **随机均匀数据的特殊性：** 代码使用的是 `[0, 1)` 均匀分布随机向量，高维均匀随机向量的近邻区分度低于真实语义 embedding；在真实文本或图像向量上，相同参数下的召回率与耗时表现会有所差异。
---
### 四、 运行结果
<img width="840" height="385" alt="8fa5b90e-68a8-4413-917b-b28ca2984203" src="https://github.com/user-attachments/assets/5af34fde-c708-40ce-9c4d-ea11ef657550" />
