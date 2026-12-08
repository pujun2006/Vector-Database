The Impact of Parameter Adjustments on Search Accuracy and Speed.py代码实现了一个**FAISS 索引参数对比实验脚本**。它在 10,000 条 128 维随机向量上，以精确暴力检索（`IndexFlatL2`）为真值基准，系统评估不同 `nlist`、`nprobe`（针对 `IVF`）以及 `efConstruction`、`efSearch`（针对 `HNSW`）组合对**建库耗时**、**`Recall@K`** 与**单次批量查询平均耗时**的影响。



---

### 一、 辅助函数与实验基准

1. **`recall_at_k(ground_truth, predicted)`（相对召回率计算）**
* 将 `Flat` 精确检索返回的 Top-K 索引集合作为真值（`gt_set`），逐行统计近似检索结果（`pred_set`）与真值的交集比例并取均值。
* 跳过 `-1` 占位 ID，保证统计结果反映真实有效近邻命中率。


2. **`measure_search_ms(index, queries, k, repeats=30)`（稳定延迟采样）**
* 先执行一次 `index.search(queries, k)` 完成预热，降低首次调用或线程调度的冷启动误差。
* 使用 `time.perf_counter()` 连续运行 `repeats`（默认 30）次批量检索（`num_queries = 20`），计算单次批量查询的平均毫秒耗时。


3. **精确检索基线（`Flat`）**
* 在进入参数循环前先构建 `IndexFlatL2` 并获取 `gt_indices` 与 `flat_ms`，作为后续所有近似索引组合的精度对照标准。



---

### 二、 两大索引参数实验结构

| 实验模块 | 固定参数 | 遍历参数 | 统计指标 |
| --- | --- | --- | --- |
| **IVF 参数测试**（`IndexIVFFlat`） | `dimension=128`、`num_vectors=10000`、`k=5`、`METRIC_L2` | `nlist` $\in$ `[10, 100, 500]`；`nprobe` $\in$ `[1, 10, 50]`（实际生效 `min(nprobe, nlist)`） | 建库耗时（`train + add`）、`Recall@5`、平均查询耗时 |
| **HNSW 参数测试**（`IndexHNSWFlat`） | `dimension=128`、`num_vectors=10000`、`M=16`、`k=5`、`METRIC_L2` | `efConstruction` $\in$ `[16, 32, 64]`；`efSearch` $\in$ `[10, 30, 50]` | 建图耗时（`add`）、`Recall@5`、平均查询耗时 |

* **IVF 部分：** 外层循环按 `nlist` 重新初始化、训练聚类中心并入库，记录单次建库耗时；内层循环动态修改 `ivf_index.nprobe`，在 `raw_nprobe > nlist` 时截断并标注提示，输出对应 `Recall@5` 与查询耗时。
* **HNSW 部分：** 外层循环设置 `hnsw_index.hnsw.efConstruction` 并调用 `add(data)` 建图，统计建图耗时；内层循环动态调整 `hnsw_index.hnsw.efSearch`，评估不同查询搜索宽度下的召回率与延迟。

---

### 三、 关键工程细节与使用提示

* **区分建库参数与查询参数：** `nlist` 和 `efConstruction` 改变索引结构与构建时间，每次调整都需要重新建库；`nprobe` 和 `efSearch` 仅控制查询搜索广度，可在已有索引上直接热调整。
* **数据分布与规模特征：** 脚本使用 `np.random.default_rng(42)` 生成均匀随机 `float32` 向量，且数据量为 10,000 条。在更大规模数据集或真实语义向量上，`nlist`、`M`、`efConstruction` 的最佳取值区间及召回曲线斜率会有所不同。
* **拓展评估维度：** 若用于生产选型，建议在此基础上补充索引内存占用统计与 P95/P99 尾延迟观测，以便在满足业务召回阈值的前提下选出性价比最高的配置。

---
### 四、 运行结果
<img width="700" height="345" alt="76eea7f0-73ea-4f6e-8fa6-f2a41a0d3aab" src="https://github.com/user-attachments/assets/2f63c89d-6ac5-4a83-9576-cb5317c09bdf" />
<img width="625" height="559" alt="bd265886-e57b-4e73-bf03-9b16b98527af" src="https://github.com/user-attachments/assets/0bb9658a-342c-42e0-9608-bc6e9045a63c" />


  
