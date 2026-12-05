import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.spatial.distance import cdist


def generate_vector_database(
    num_vectors: int = 10000,
    dimensions: int = 50,
    seed: int = 42,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.random((num_vectors, dimensions), dtype=np.float32)


def top_k_from_distances(distances: np.ndarray, top_k: int) -> tuple[np.ndarray, np.ndarray]:
    k = min(top_k, distances.shape[0])
    cand_idx = np.argpartition(distances, kth=k - 1)[:k]
    order = np.argsort(distances[cand_idx])
    idx = cand_idx[order]
    return idx, distances[idx]


def brute_force_search(query: np.ndarray, database: np.ndarray, top_k: int = 5):
    q = np.asarray(query, dtype=np.float32)
    db = np.asarray(database, dtype=np.float32)
    if q.ndim == 1:
        q = q[None, :]
    distances = cdist(q, db, metric="euclidean").reshape(-1)
    return top_k_from_distances(distances, top_k)


def optimized_brute_force(query: np.ndarray, database: np.ndarray, top_k: int = 5):
    """矩阵内积展开计算欧氏距离（带非负截断保护）"""
    q = np.asarray(query, dtype=np.float32)
    db = np.asarray(database, dtype=np.float32)
    if q.ndim == 1:
        q = q[None, :]

    q_norm_sq = np.sum(q * q, axis=1, keepdims=True)          # (B, 1)
    db_norm_sq = np.sum(db * db, axis=1, keepdims=True).T     # (1, N)
    dist_sq = q_norm_sq + db_norm_sq - 2.0 * (q @ db.T)       # (B, N)
    distances = np.sqrt(np.maximum(dist_sq, 0.0)).reshape(-1)
    return top_k_from_distances(distances, top_k)


def parallel_brute_force(
    query: np.ndarray,
    database: np.ndarray,
    top_k: int = 5,
    num_threads: int = 4,
):
    """完整覆盖所有分块（含余数尾部）的并行暴力搜索"""
    q = np.asarray(query, dtype=np.float32)
    db = np.asarray(database, dtype=np.float32)
    if q.ndim == 1:
        q = q[None, :]

    n = db.shape[0]
    if n == 0:
        raise ValueError("Database is empty")

    num_workers = max(1, min(num_threads, n))
    splits = np.array_split(db, num_workers, axis=0)

    def compute_chunk(chunk: np.ndarray) -> np.ndarray:
        return cdist(q, chunk, metric="euclidean").reshape(-1)

    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        parts = list(executor.map(compute_chunk, splits))

    distances = np.concatenate(parts)
    return top_k_from_distances(distances, top_k)


def benchmark(fn, *args, repeats: int = 20) -> tuple[float, tuple[np.ndarray, np.ndarray]]:
    # 预热一次
    res = fn(*args)
    start = time.perf_counter()
    for _ in range(repeats):
        res = fn(*args)
    elapsed_ms = (time.perf_counter() - start) / repeats * 1000.0
    return elapsed_ms, res


if __name__ == "__main__":
    rng = np.random.default_rng(123)
    db = generate_vector_database(num_vectors=10000, dimensions=50, seed=42)
    q = rng.random((1, 50), dtype=np.float32)

    for name, fn in [
        ("基础暴力搜索", brute_force_search),
        ("矩阵运算优化", optimized_brute_force),
        ("并行化优化", parallel_brute_force),
    ]:
        ms, (idx, dist) = benchmark(fn, q, db, 5, repeats=30)
        print(f"{name}: 平均 {ms:.4f} ms | 索引={idx} | 距离={np.round(dist, 4)}")
