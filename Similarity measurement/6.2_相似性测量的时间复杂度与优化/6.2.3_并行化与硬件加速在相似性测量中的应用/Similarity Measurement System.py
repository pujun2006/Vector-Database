import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import psutil

try:
    import cupy as cp
    HAS_CUPY = cp.cuda.runtime.getDeviceCount() > 0
except Exception:
    cp = None
    HAS_CUPY = False


# -------------------------------
# 1. 数据管理模块
# -------------------------------
def load_vectors(size: int, dimensions: int, seed: int = 42) -> np.ndarray:
    """生成形状为 (size, dimensions) 的浮点向量集。"""
    if size <= 0 or dimensions <= 0:
        raise ValueError(f"size 和 dimensions 必须为正整数，当前为 ({size}, {dimensions})")
    rng = np.random.default_rng(seed)
    return rng.random((size, dimensions), dtype=np.float32)


def normalize_rows(vectors: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """对二维向量集按行做 L2 归一化，安全处理零向量。"""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"期望二维数组 (N, D)，当前形状为 {arr.shape}")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.maximum(norms, eps)


# -------------------------------
# 2. 距离与相似性计算模块
# -------------------------------
def _single_query_metric(database: np.ndarray, query: np.ndarray, metric: str) -> np.ndarray:
    """计算单个查询向量 (D,) 与数据库 (N, D) 的距离或相似度分数（分数越高越相似）。"""
    if metric == "euclidean_neg":
        # 返回负欧氏距离，便于统一“越大越相似”的排序接口
        dists = np.linalg.norm(database - query, axis=1)
        return -dists
    if metric == "cosine":
        # 若已归一化，点积即余弦相似度；此处显式除模长保证通用性
        q_norm = max(float(np.linalg.norm(query)), 1e-12)
        d_norms = np.maximum(np.linalg.norm(database, axis=1), 1e-12)
        return (database @ query) / (d_norms * q_norm)
    raise ValueError(f"不支持的度量方式: {metric}")


def compute_similarity_parallel(
    database: np.ndarray,
    queries: np.ndarray,
    metric: str = "cosine",
    num_threads: int = 4,
) -> np.ndarray:
    """
    使用线程池按数据库分块并行计算查询矩阵 (M, D) 与库 (N, D) 的相似度矩阵 (M, N)。
    完整覆盖所有样本，不丢弃余数行。
    """
    n_samples = database.shape[0]
    workers = max(1, min(num_threads, n_samples))
    edges = np.linspace(0, n_samples, workers + 1, dtype=int)

    def worker(start: int, end: int) -> np.ndarray:
        sub_db = database[start:end]
        scores = np.empty((queries.shape[0], end - start), dtype=np.float32)
        for q_idx, q in enumerate(queries):
            scores[q_idx] = _single_query_metric(sub_db, q, metric=metric)
        return scores

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(worker, int(edges[i]), int(edges[i + 1])) for i in range(workers)]
        chunks = [f.result() for f in futures]

    return np.concatenate(chunks, axis=1)


def compute_similarity_gpu(
    database: np.ndarray,
    queries: np.ndarray,
    metric: str = "cosine",
    repeats: int = 3,
) -> tuple[np.ndarray, float]:
    """
    使用 CuPy 在 GPU 上计算相似度矩阵 (M, N)，返回 (结果数组, 纯计算平均耗时秒)。
    """
    if not HAS_CUPY:
        raise RuntimeError("当前环境未检测到可用 CUDA GPU 或 CuPy")

    db_gpu = cp.asarray(database, dtype=cp.float32)
    q_gpu = cp.asarray(queries, dtype=cp.float32)

    def _run_kernel() -> cp.ndarray:
        if metric == "cosine":
            q_norms = cp.maximum(cp.linalg.norm(q_gpu, axis=1, keepdims=True), 1e-12)
            db_norms = cp.maximum(cp.linalg.norm(db_gpu, axis=1, keepdims=True), 1e-12)
            return (q_gpu @ db_gpu.T) / (q_norms @ db_norms.T)
        if metric == "euclidean_neg":
            # (M, 1, D) - (1, N, D) 仅适合中小矩阵；大规模建议分块或用范数展开
            diff = q_gpu[:, None, :] - db_gpu[None, :, :]
            return -cp.linalg.norm(diff, axis=2)
        raise ValueError(f"不支持的度量方式: {metric}")

    # 预热并同步
    _ = _run_kernel()
    cp.cuda.Stream.null.synchronize()

    times = []
    out_gpu = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        out_gpu = _run_kernel()
        cp.cuda.Stream.null.synchronize()
        times.append(time.perf_counter() - t0)

    return cp.asnumpy(out_gpu), float(np.mean(times))


def top_k_similar(scores: np.ndarray, k: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """从相似度矩阵 (M, N) 中提取每个查询的 Top-K 索引与得分（降序）。"""
    if k <= 0 or k > scores.shape[1]:
        raise ValueError(f"k 必须在 [1, {scores.shape[1]}] 内，当前为 {k}")
    idx_unsorted = np.argpartition(-scores, kth=k - 1, axis=1)[:, :k]
    row_indices = np.arange(scores.shape[0])[:, None]
    part_scores = scores[row_indices, idx_unsorted]
    order = np.argsort(-part_scores, axis=1)
    top_indices = idx_unsorted[row_indices, order]
    top_scores = part_scores[row_indices, order]
    return top_indices, top_scores


# -------------------------------
# 3. 性能监控模块
# -------------------------------
def get_system_snapshot() -> dict[str, float]:
    """获取当前进程内存与系统整体 CPU/内存占用快照（非阻塞）。"""
    proc = psutil.Process()
    rss_mb = proc.memory_info().rss / (1024 ** 2)
    vm = psutil.virtual_memory()
    return {
        "system_cpu_pct": float(psutil.cpu_percent(interval=None)),
        "system_mem_pct": float(vm.percent),
        "process_rss_mb": float(rss_mb),
    }


# -------------------------------
# 主程序：整合各模块
# -------------------------------
if __name__ == "__main__":
    data_size = 50000
    dimensions = 64
    query_size = 8
    top_k = 5
    metric_type = "cosine"

    # 1. 数据加载与归一化
    raw_db = load_vectors(data_size, dimensions, seed=42)
    raw_queries = load_vectors(query_size, dimensions, seed=100)
    db_norm = normalize_rows(raw_db)
    queries_norm = normalize_rows(raw_queries)

    _ = psutil.cpu_percent(interval=None)  # 初始化非阻塞 CPU 采样基线

    # 2. CPU 多线程并行相似性计算
    t0 = time.perf_counter()
    cpu_scores = compute_similarity_parallel(db_norm, queries_norm, metric=metric_type, num_threads=4)
    cpu_elapsed = time.perf_counter() - t0
    cpu_top_idx, cpu_top_scores = top_k_similar(cpu_scores, k=top_k)

    snap_after_cpu = get_system_snapshot()

    print(f"度量方式: {metric_type} | 库规模: ({data_size}, {dimensions}) | 查询数: {query_size}")
    print(f"CPU 并行计算耗时: {cpu_elapsed:.4f} s")
    print(f"查询 0 Top-{top_k} 索引: {cpu_top_idx[0].tolist()}")
    print(f"查询 0 Top-{top_k} 得分: {[round(float(x), 4) for x in cpu_top_scores[0]]}")
    print(
        f"资源快照 -> 系统CPU: {snap_after_cpu['system_cpu_pct']:.1f}%, "
        f"系统内存: {snap_after_cpu['system_mem_pct']:.1f}%, "
        f"当前进程RSS: {snap_after_cpu['process_rss_mb']:.1f} MB"
    )

    # 3. GPU 加速计算（若环境可用）
    if HAS_CUPY:
        gpu_scores, gpu_kernel_time = compute_similarity_gpu(db_norm, queries_norm, metric=metric_type)
        gpu_top_idx, gpu_top_scores = top_k_similar(gpu_scores, k=top_k)
        assert np.allclose(cpu_scores, gpu_scores, atol=1e-4), "CPU 与 GPU 相似度结果差异过大"
        print(f"GPU 纯计算平均耗时: {gpu_kernel_time:.4f} s | 首查询 Top-{top_k} 索引: {gpu_top_idx[0].tolist()}")
    else:
        print("提示: 当前未检测到 CuPy/CUDA GPU，已跳过 GPU 加速分支。")
