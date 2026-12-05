Brute-force search optimization.py代码实现了一个完整的**暴力向量检索与性能基准对比实验**，涵盖随机向量数据生成、公共 Top-K 筛选、三种欧氏距离暴力检索变体，以及带预热与多次取平均的耗时评测。

---

### 一、 数据生成与公共 Top-K 筛选模块

#### 1. `generate_vector_database`

```python
def generate_vector_database(
    num_vectors: int = 10000,
    dimensions: int = 50,
    seed: int = 42,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.random((num_vectors, dimensions), dtype=np.float32)

```

* **隔离随机状态**：使用 `np.random.default_rng(seed)` 构造局部随机数生成器，不会修改全局随机种子，保证数据库生成结果可复现且不干扰外部抽样。
* **指定 `float32**`：相比默认的 `float64`，内存占用减半（`10000 × 50 × 4 bytes ≈ 1.91 MiB`），更贴近向量检索与机器学习推理常见精度。

#### 2. `top_k_from_distances`

```python
def top_k_from_distances(distances: np.ndarray, top_k: int) -> tuple[np.ndarray, np.ndarray]:
    k = min(top_k, distances.shape[0])
    cand_idx = np.argpartition(distances, kth=k - 1)[:k]
    order = np.argsort(distances[cand_idx])
    idx = cand_idx[order]
    return idx, distances[idx]

```

* **防越界裁剪**：当 `top_k` 大于向量总数时，用 `min(top_k, distances.shape[0])` 限制 `k`。
* **两段式 Top-$K$ 提取**：先用 `np.argpartition` 以平均 $O(N)$ 时间找出最小的 `k` 个无序候选索引，再仅对这 `k` 个候选执行 `np.argsort` 得到精确升序排列，避免对整段数组做 $O(N \log N)$ 全排序。

---

### 二、 三种暴力搜索实现

#### 1. `brute_force_search`（基线版本）

* 将 `query` 与 `database` 统一转为 `float32`；若 `query` 为一维 `(d,)`，通过 `q[None, :]` 升维为 `(1, d)`。
* 调用 `scipy.spatial.distance.cdist(q, db, metric="euclidean").reshape(-1)` 直接计算全量欧氏距离，作为精确结果和耗时基线。

#### 2. `optimized_brute_force`（矩阵内积展开）

* 展开欧氏距离平方公式：

$$\Vert{}q - x_i\Vert{}_2^2 = \Vert{}q\Vert{}_2^2 + \Vert{}x_i\Vert{}_2^2 - 2 q^\top x_i$$


* 分别计算查询平方模长 `q_norm_sq`（形状 `(B, 1)`）、库向量平方模长 `db_norm_sq`（形状 `(1, N)`）与矩阵乘积 `q @ db.T`（形状 `(B, N)`）。
* 使用 `np.maximum(dist_sq, 0.0)` 截断浮点舍入可能产生的微小负数，防止 `np.sqrt` 出现 `NaN`；同时支持单条查询与批量查询。

#### 3. `parallel_brute_force`（多线程分块计算）

* 校验 `db.shape[0] == 0` 时显式抛出 `ValueError`，并用 `num_workers = max(1, min(num_threads, n))` 控制线程上限。
* 使用 `np.array_split(db, num_workers, axis=0)` 切分数据，即使总数无法整除线程数也会完整覆盖全部向量（不会漏掉尾部）。
* 通过 `ThreadPoolExecutor` 并发计算各分块距离，再用 `np.concatenate(parts)` 拼接后交由 `top_k_from_distances` 筛选。

---

### 三、 性能评测与主入口（`benchmark` 与 `__main__`）

* **预热与高精度计时**：`benchmark` 先跑一次 `fn(*args)` 完成初始化/缓存预热，再使用 `time.perf_counter()` 循环执行 `repeats`（此处为 `30`）次并取平均耗时（单位 `ms`），降低单次运行与冷启动抖动。
* **结果与效率同屏输出**：主入口用独立随机源 `rng = np.random.default_rng(123)` 生成查询向量，依次输出三种方法的平均耗时、Top-5 索引与距离（保留 4 位小数），方便直观验证**召回/距离一致性**与**不同实现在当前数据规模下的实际表现**。
---

### 四、 运行结果
<img width="1045" height="90" alt="7a184f9f-c573-4912-8979-e88900aa9ed5" src="https://github.com/user-attachments/assets/46acf6ba-2ba8-4e93-88c6-59fe1605feaa" />
并行化优化（`3.0662 ms`）比基础暴力搜索（`1.6559 ms`）更慢，核心原因是**单次计算任务太小（仅 `10,000 × 50` 的欧氏距离），而多线程调度、任务切分与结果拼接的额外开销超过了并行计算省下的时间**。结果索引 `[4833 1711 6042 8861 2542]` 和距离完全一致，说明结果正确，只是在当前规模下“杀鸡用了牛刀”。
<img width="1150" height="645" alt="4c396f60-f6bf-4e41-ae80-e65b5adb6790" src="https://github.com/user-attachments/assets/07147088-fea7-412e-bb14-c6c489c18fd1" />

如图中线程池调度流程所示，任务先进入队列再分配给工作线程执行，当单块计算耗时极短时，调度和同步成本会占据主导。

---

#### 1. 变慢的四个具体原因

* **计算粒度过小，调度开销占主导**
`10,000` 个 `50` 维向量的欧氏距离计算在现代 CPU 上本身就只需约 `1.6 ms`。拆成 4 份后每份只有 `2,500 × 50`，单块计算时间极短，但 `ThreadPoolExecutor` 的任务提交、唤醒线程、等待完成和结果合并（`np.concatenate`）都会带来额外耗时。
* **底层 BLAS/SciPy 算子可能已在内部多线程运行**
`cdist` 和 NumPy 矩阵运算底层调用的是已编译的 C/Fortran 或 BLAS 库，部分实现本身就会在内部使用多线程或 SIMD 向量指令。外层再套一层 `ThreadPoolExecutor` 切分小块，容易引发线程竞争与上下文切换，反而拉低整体效率。
* **切分与拼接增加了额外内存与拷贝成本**
`np.array_split` 生成多个子视图，各线程算完后还要通过 `np.concatenate(parts)` 把 4 段距离数组重新拼成一个完整数组，再做一次 `top_k_from_distances`。
* **矩阵运算优化（`1.0706 ms`）为什么更快**
它把欧氏距离拆成向量/矩阵乘积（`q @ db.T`）与范数运算，单次调用即可连续访存并触发底层高效矩阵算子，没有线程切换与分块拼接负担，因此在当前规模下更快。

---

#### 2. 什么时候并行化才会反超？

通常需要满足以下至少一个条件，多线程/多进程并行化才会体现出优势：

* **数据量或维度显著增大**：例如从 `10,000 × 50` 扩大到 `500,000+ × 768` 或更高维度，单块计算耗时明显大于线程调度耗时。
* **改为批量查询**：一次传入一批查询向量（如 `(64, d)` 或 `(256, d)`），计算量成倍放大，并行分块更能摊薄调度成本。
* **调优分块与线程数**：避免把极小数组强行拆成太多线程，可按分块大小（如每块至少数万条向量）动态决定是否启用线程池或进程池。

---

#### 3. 实用改法：按规模决定是否启用并行

可以在 `parallel_brute_force` 中加入最小分块阈值，当数据量较小时直接走单线程快速路径，避免小规模下的负优化：

```python
def smart_parallel_brute_force(
    query: np.ndarray,
    database: np.ndarray,
    top_k: int = 5,
    num_threads: int = 4,
    min_chunk_size: int = 50_000,
):
    q = np.asarray(query, dtype=np.float32)
    db = np.asarray(database, dtype=np.float32)
    if q.ndim == 1:
        q = q[None, :]

    n = db.shape[0]
    if n == 0:
        raise ValueError("Database is empty")

    # 数据量较小时直接单线程执行，避免线程调度与拼接开销
    if n < min_chunk_size or num_threads <= 1:
        distances = cdist(q, db, metric="euclidean").reshape(-1)
        return top_k_from_distances(distances, top_k)

    num_workers = max(1, min(num_threads, n // min_chunk_size))
    splits = np.array_split(db, num_workers, axis=0)

    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        parts = list(
            executor.map(lambda chunk: cdist(q, chunk, metric="euclidean").reshape(-1), splits)
        )

    distances = np.concatenate(parts)
    return top_k_from_distances(distances, top_k)

```
