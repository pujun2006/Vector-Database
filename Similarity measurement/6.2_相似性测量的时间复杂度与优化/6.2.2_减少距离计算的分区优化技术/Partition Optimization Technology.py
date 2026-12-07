import time
import numpy as np
from sklearn.neighbors import KDTree


def brute_force_knn(data: np.ndarray, queries: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """
    暴力计算欧氏距离并返回前 k 个最近邻的距离与索引。
    返回形状: distances (M, k), indices (M, k)
    """
    n_samples = data.shape[0]
    if k <= 0 or k > n_samples:
        raise ValueError(f"k 必须在 [1, {n_samples}] 范围内，当前为 {k}")

    m_queries = queries.shape[0]
    all_dists = np.empty((m_queries, k), dtype=np.float64)
    all_indices = np.empty((m_queries, k), dtype=np.int64)

    for i, query in enumerate(queries):
        dists = np.linalg.norm(data - query, axis=1)
        nearest_idx = np.argsort(dists)[:k]
        all_indices[i] = nearest_idx
        all_dists[i] = dists[nearest_idx]

    return all_dists, all_indices


def run_partition_benchmark(
    data_size: int = 2000,
    dimensions: int = 3,
    query_size: int = 50,
    k: int = 5,
    repeats: int = 5,
    seed: int = 42,
) -> None:
    """
    对比 KD-Tree 分区检索与暴力搜索的建树时间、查询时间及结果一致性。
    """
    rng = np.random.default_rng(seed)
    data = rng.random((data_size, dimensions))
    queries = rng.random((query_size, dimensions))

    # 1. 建树耗时（分区阶段）
    build_start = time.perf_counter()
    kd_tree = KDTree(data, leaf_size=30, metric="euclidean")
    build_time = time.perf_counter() - build_start

    # 2. KD-Tree 查询耗时（多次取平均）
    _ = kd_tree.query(queries, k=k)  # 预热
    kd_times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        kd_dists, kd_indices = kd_tree.query(queries, k=k)
        kd_times.append(time.perf_counter() - t0)
    kd_query_time = float(np.mean(kd_times))

    # 3. 暴力搜索查询耗时（多次取平均）
    _ = brute_force_knn(data, queries, k=k)  # 预热
    bf_times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        bf_dists, bf_indices = brute_force_knn(data, queries, k=k)
        bf_times.append(time.perf_counter() - t0)
    bf_query_time = float(np.mean(bf_times))

    # 4. 校验最近邻索引与距离一致性
    assert np.array_equal(kd_indices, bf_indices), "KD-Tree 与暴力搜索的最近邻索引不一致"
    assert np.allclose(kd_dists, bf_dists, atol=1e-12), "KD-Tree 与暴力搜索的距离数值不一致"

    print(f"=== 规模: N={data_size}, D={dimensions}, Queries={query_size}, k={k} ===")
    print(f"KD-Tree 建树耗时:     {build_time * 1000:.4f} ms")
    print(f"KD-Tree 平均查询耗时: {kd_query_time * 1000:.4f} ms")
    print(f"暴力搜索平均查询耗时: {bf_query_time * 1000:.4f} ms")
    if kd_query_time > 0:
        print(f"查询加速比 (暴力/KD): {bf_query_time / kd_query_time:.2f}x")
    print("结果校验: KD-Tree 与暴力搜索 Top-K 结果完全一致\n")


if __name__ == "__main__":
    # 低维场景：空间划分剪枝通常更明显
    run_partition_benchmark(data_size=5000, dimensions=3, query_size=100, k=5, repeats=5, seed=42)
    # 较高维度场景：观察维度升高时分区剪枝效率的变化
    run_partition_benchmark(data_size=5000, dimensions=32, query_size=100, k=5, repeats=5, seed=42)
