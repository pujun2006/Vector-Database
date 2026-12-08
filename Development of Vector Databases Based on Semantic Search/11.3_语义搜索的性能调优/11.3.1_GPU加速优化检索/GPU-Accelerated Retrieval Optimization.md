GPU-Accelerated Retrieval Optimization.py代码实现了一个**面向 FAISS CPU 与 GPU 向量检索的性能基准评测脚本**，重点对比 `CPU Flat`、`GPU Flat` 以及 `GPU IVF` 在建库耗时、批量检索耗时、QPS（每秒查询数）与 `Recall@10`（召回率）上的表现。

---

### 1. 数据生成与 CPU 索引构造（`generate_vectors`、`create_cpu_index`、`build_cpu_index_with_timing`）

* **`generate_vectors`**：通过 `np.random.default_rng(seed)` 生成指定数量和维度的 `float32` 向量，使库向量集与查询集使用独立随机种子（`seed=42` 与 `seed=100`），避免查询向量与库中数据完全重合。
* **`create_cpu_index`**：按 `use_ivf` 开关创建基础 CPU 索引：
* `use_ivf=False` 时创建 `faiss.IndexFlatL2(dimension)`（暴力精确 L2 距离检索）。
* `use_ivf=True` 时以 `IndexFlatL2` 为量化器创建 `IndexIVFFlat(quantizer, dimension, nlist, faiss.METRIC_L2)`（倒排聚类索引）。


* **`build_cpu_index_with_timing`**：使用 `time.perf_counter()` 记录完整的构建耗时（含 `train` 与 `add`），返回索引对象与耗时（秒）。

---

### 2. GPU 资源管理与 GPU 索引构建（`build_gpu_index_with_timing`）

* **环境检测**：先通过 `hasattr(faiss, "StandardGpuResources")` 判断当前环境是否装有支持 GPU 的 FAISS 版本，避免在纯 CPU 环境下直接报属性错误。
* **显存池生命周期管理**：实例化 `gpu_resources = faiss.StandardGpuResources()` 并在返回时一并传出，确保调用方保留引用，防止显存资源池提前释放。
* **CPU 索引迁移与建库**：先在 CPU 侧创建索引（若为 IVF 则先执行 `train(vectors)`），调用 `faiss.index_cpu_to_gpu(gpu_resources, gpu_id, cpu_index)` 将索引迁移至指定 GPU 卡（如 `gpu_id=0`），再执行 `gpu_index.add(vectors)` 完成向量入库并统计总建库时间。

---

### 3. 批量检索基准、召回率与评测主流程（`benchmark_search`、`compute_recall_at_k`、`test_gpu_acceleration`）

* **`benchmark_search`**：
* 若索引支持 `nprobe`（如 IVF），先将其设为指定值，控制检索时探测的聚类中心数量。
* 先用前几条查询做一次预热，消除首次 CUDA 内核启动或初始化对计时的干扰，再统计批量 `search` 耗时与 `QPS = len(queries) / elapsed`。


* **`compute_recall_at_k`**：以精确检索返回的 `gt_indices` 为基准，计算近似索引预测结果 `pred_indices` 在 Top-K 内的平均交集比例，用来衡量加速带来的精度折损。
* **`test_gpu_acceleration`**：在 `100,000` 条 `128` 维向量与 `500` 条查询的规模下，先以 `CPU Flat` 跑出精确真值与耗时，随后在可用 GPU 环境下依次测试 `GPU Flat` 与 `GPU IVF (nprobe=16)`，最后汇总打印 `Build(s)`、`Search(s)`、`QPS` 与 `Recall@10` 对比表。
---
### 4. 运行结果
<img width="751" height="116" alt="85490a16-9282-4468-8b8d-1b67b84f5338" src="https://github.com/user-attachments/assets/bae36df6-4c97-4ee7-84fb-19aa95791aab" />
