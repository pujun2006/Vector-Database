Similarity Measurement System.py代码实现了一个**向量相似性检索与性能对比基准测试框架**，涵盖数据生成与归一化、CPU 多线程分块计算、CuPy GPU 加速计算、Top-K 排序以及系统资源监控。

---

### 整体架构与设计亮点

* **统一“分数越高越相似”的接口**：余弦相似度天然满足“越大越相似”，欧氏距离则通过取负（`-dists`）转换为负欧氏距离，使下游 `top_k_similar` 无需关心具体度量语义。
* **安全的数值边界处理**：在归一化与除模长时使用 `np.maximum(..., 1e-12)` / `cp.maximum(..., 1e-12)` 防止零向量除零；在 Top-K 提取时使用 `np.argpartition`（时间复杂度 $O(N)$）替代全排序（$O(N \log N)$），再对选出的 $K$ 个元素局部排序。
* **优雅的硬件降级**：通过 `try ... except` 检测 `cupy` 与 CUDA 设备可用性，无 GPU 环境也能完整运行 CPU 流程并给出提示。

---

### 分模块详细说明

#### 1. 数据管理模块（`load_vectors`、`normalize_rows`）

* **`load_vectors(size, dimensions, seed=42)`**：校验正整数参数后，使用现代随机数生成器 `np.random.default_rng(seed)` 生成 `(size, dimensions)` 的 `float32` 向量集，保证实验可复现且内存占用可控。
* **`normalize_rows(vectors, eps=1e-12)`**：校验输入为二维数组 `(N, D)`，计算每行 L2 范数（`axis=1, keepdims=True`）并做行归一化。注意：在 `主程序` 中 `db_norm` 和 `queries_norm` 已经归一化，但 `_single_query_metric` 与 `compute_similarity_gpu` 仍显式除以范数，保证了函数对未归一化输入的独立可用性。

#### 2. 距离与相似性计算模块

* **`_single_query_metric(database, query, metric)`**：
* `euclidean_neg`：计算单条查询向量与库中所有向量的欧氏距离并取负。
* `cosine`：计算点积 `database @ query` 并除以各自范数乘积。


* **`compute_similarity_parallel(database, queries, metric="cosine", num_threads=4)`**：
* 使用 `np.linspace(0, n_samples, workers + 1, dtype=int)` 将数据库切分为 `workers` 个连续区间，**完整覆盖所有样本**（不会丢弃余数行）。
* 使用 `ThreadPoolExecutor` 并行计算各分块，最后沿列方向（`axis=1`）拼接成 `(M, N)` 相似度矩阵。
* **性能特征**：NumPy 的矩阵运算与 `linalg.norm` 在底层通常会释放 GIL，因此多线程对大矩阵有一定帮助；但对 `query_size=8` 这类小查询批，循环逐条调用 `_single_query_metric` 的 Python 开销和多次范数重复计算会占一定比例。


* **`compute_similarity_gpu(database, queries, metric="cosine", repeats=3)`**：
* 将输入搬运至显存（`cp.asarray(..., dtype=cp.float32)`）。
* 先执行一次 `_run_kernel()` 预热并调用 `cp.cuda.Stream.null.synchronize()` 消除冷启动与异步调度干扰，随后统计 `repeats` 次纯计算平均耗时（每次均同步计时），最后用 `cp.asnumpy` 取回结果。
* `euclidean_neg` 分支使用广播 `q_gpu[:, None, :] - db_gpu[None, :, :]` 生成 `(M, N, D)` 中间张量，仅适合中小规模；大规模时通常改用范数展开 $\Vert{}x - y\Vert{}_2^2 = \Vert{}x\Vert{}_2^2 + \Vert{}y\Vert{}_2^2 - 2 x \cdot y^\top$ 或分块计算以节省显存。


* **`top_k_similar(scores, k=5)`**：
* 先校验 `k` 在 `[1, N]` 范围内。
* 用 `np.argpartition(-scores, kth=k - 1, axis=1)[:, :k]` 找出每行最大的 $k$ 个元素索引（无序），再通过 `np.argsort(-part_scores, axis=1)` 对这 $k$ 个分数做降序排列并重排索引。



#### 3. 性能监控模块（`get_system_snapshot`）

* 利用 `psutil.Process().memory_info().rss` 获取当前进程常驻内存（MB），结合 `psutil.virtual_memory().percent` 与非阻塞 `psutil.cpu_percent(interval=None)` 返回快照。
* 主程序中先调用一次 `_ = psutil.cpu_percent(interval=None)` 建立采样基线，使后续快照能反映自上次采样以来的 CPU 占用变化。

#### 4. 主程序流程

* 设定 `data_size=50000`、`dimensions=64`、`query_size=8`、`top_k=5`、`metric_type="cosine"`。
* 依次完成数据生成与归一化、CPU 多线程计算与 Top-K 提取、系统快照打印；若 `HAS_CUPY` 为真，则运行 GPU 计算、校验 CPU 与 GPU 结果在 `atol=1e-4` 内一致，并输出 GPU 纯计算耗时与首查询 Top-K 索引。

---

### 运行结果

<img width="786" height="135" alt="ce5bee44-4540-4b84-a27a-e75e667d784e" src="https://github.com/user-attachments/assets/4369540b-d250-485b-b233-7d6765f3dd5d" />

---
### 可进一步优化的方向

* **向量化 CPU 计算**：在 `_single_query_metric` 或 `compute_similarity_parallel` 中直接用矩阵乘法 `(queries @ sub_db.T)` 替代逐条 `for q in queries` 循环，通常能显著降低 Python 循环与重复求模的开销。
* **欧氏距离显存优化**：若在 GPU 上处理较大的 `M`、`N` 或 `D`，将 `euclidean_neg` 改为范数展开或分批计算，可避免 `(M, N, D)` 广播导致的显存溢出（OOM）。





