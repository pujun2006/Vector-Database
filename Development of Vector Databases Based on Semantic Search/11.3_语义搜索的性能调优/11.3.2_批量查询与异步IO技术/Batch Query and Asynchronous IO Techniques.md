Batch Query and Asynchronous IO Techniques.py代码实现了一个**结合整批 FAISS 检索、分批并发调度与非阻塞异步 I/O 衔接的检索评测与演示脚本**，核心链路是：**生成库向量与查询向量 $\rightarrow$ 构建 `IndexFlatL2` 索引 $\rightarrow$ 整批检索计时 $\rightarrow$ 信号量限流下分批并发检索 + 异步 I/O 后处理 $\rightarrow$ 合并校验结果一致性**。

---

### 1. 数据生成、索引构建与整批查询（`generate_vectors`、`build_faiss_index`、`batch_query`）

* **`generate_vectors`**：通过 `np.random.default_rng(seed)` 生成 `(num_vectors, dimension)` 的 `float32` 向量数组；库向量与查询向量采用不同随机种子，避免查询集与库数据完全相同。
* **`build_faiss_index`**：读取向量维度后实例化 `faiss.IndexFlatL2(dimension)`（L2 欧氏距离精确检索），调用 `index.add(vectors)` 将向量写入内存索引。
* **`batch_query`**：接收整批 `query_vectors` 直接调用 `index.search(query_vectors, top_k)`；若输入为空数组，则返回对应形状的空 `float32` 距离数组与 `int64` 索引数组，方便复用底层矩阵与 SIMD 批处理计算。

---

### 2. 异步 I/O 与限流并发调度（`simulate_async_postprocess`、`async_query_worker`、`async_query_scheduler`）

* **`simulate_async_postprocess`**：通过 `await asyncio.sleep(delay)` 模拟非阻塞异步 I/O 阶段（如异步写审计日志、请求外部元数据服务等），在等待期间让出事件循环控制权。
* **`async_query_worker`**：
* 获取当前运行的事件循环 `loop = asyncio.get_running_loop()`。
* 在 `async with semaphore:` 限流块内，通过 `await loop.run_in_executor(None, index.search, query_batch, top_k)` 将同步的 FAISS 内存检索交给线程池执行，避免阻塞事件循环。
* 检索完成后衔接 `await simulate_async_postprocess(batch_idx)` 执行异步 I/O 操作，返回批次号、距离、索引与 I/O 状态。


* **`async_query_scheduler`**：创建 `asyncio.Semaphore(max_concurrency)` 控制同时进入执行器的最大批次数，用列表推导式生成所有批次协程并通过 `await asyncio.gather(*tasks)` 并发等待全部完成。

---

### 3. 基准计时与结果一致性校验（`run_benchmark_and_demo`）

* **整批查询阶段**：在 `20,000` 条 `128` 维库向量上对 `400` 条查询向量一次性执行 `batch_query`，用 `time.perf_counter()` 记录毫秒级耗时并打印前两条 Top-3 距离。
* **分批并发 + 异步 I/O 阶段**：用 `np.array_split(query_vectors, 8)` 将查询拆成 8 个子批次，在 `max_concurrency=4` 限制下并发运行 `async_query_scheduler`，统计总耗时并展示前几个批次的状态与距离。
* **一致性验证**：通过 `np.vstack([item[2] for item in async_results])` 拼接分批返回的索引矩阵，并与整批检索的 `batch_indices` 做 `np.array_equal` 对比，确认分批调度与整批计算返回的 Top-K 索引完全一致。
---
### 4. 运行结果
<img width="701" height="250" alt="1c77119c-923a-4704-b6b7-2e2e7fee9107" src="https://github.com/user-attachments/assets/e6f91301-8e4d-47cf-8fbb-89b674739c4b" />
