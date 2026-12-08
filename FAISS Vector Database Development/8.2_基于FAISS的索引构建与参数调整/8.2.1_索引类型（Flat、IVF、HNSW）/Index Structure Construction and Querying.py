import time
import numpy as np
import faiss


def recall_at_k(ground_truth_indices: np.ndarray, approx_indices: np.ndarray) -> float:
    """计算相对于精确检索（Flat）的平均 Recall@K。"""
    recalls = []
    for gt_row, pred_row in zip(ground_truth_indices, approx_indices):
        gt_set = set(gt_row[gt_row != -1].tolist())
        if not gt_set:
            continue
        pred_set = set(pred_row[pred_row != -1].tolist())
        recalls.append(len(gt_set & pred_set) / len(gt_set))
    return float(np.mean(recalls)) if recalls else 0.0


def benchmark_search_ms(index: faiss.Index, queries: np.ndarray, k: int, repeats: int = 50) -> tuple[np.ndarray, np.ndarray, float]:
    """预热后执行多次检索，返回距离、索引与单次平均耗时（毫秒）。"""
    index.search(queries, k)  # 预热
    t0 = time.perf_counter()
    dists = np.empty((queries.shape[0], k), dtype=np.float32)
    inds = np.empty((queries.shape[0], k), dtype=np.int64)
    for _ in range(repeats):
        dists, inds = index.search(queries, k)
    avg_ms = ((time.perf_counter() - t0) / repeats) * 1000.0
    return dists, inds, avg_ms


def main() -> None:
    rng = np.random.default_rng(42)
    dimension = 128
    num_vectors = 10000
    num_queries = 20
    k = 5

    data = np.ascontiguousarray(rng.random((num_vectors, dimension), dtype=np.float32))
    query_vectors = np.ascontiguousarray(rng.random((num_queries, dimension), dtype=np.float32))

    # 1. Flat 索引构建与检索
    print("=== 1. Flat 索引（精确暴力检索）===")
    t_build_start = time.perf_counter()
    flat_index = faiss.IndexFlatL2(dimension)
    flat_index.add(data)
    flat_build_ms = (time.perf_counter() - t_build_start) * 1000.0

    flat_dists, flat_inds, flat_search_ms = benchmark_search_ms(flat_index, query_vectors, k)
    print(f"is_trained: {flat_index.is_trained}, ntotal: {flat_index.ntotal}")
    print(f"构建耗时: {flat_build_ms:.2f} ms | 单次批量查询平均耗时: {flat_search_ms:.4f} ms")
    print(f"首条查询 Top-{k} 索引: {flat_inds[0]}")

    # 2. IVF 索引构建与检索（需先 train 再 add）
    print("\n=== 2. IVF 索引（倒排聚类检索）===")
    nlist = 100
    nprobe = 10  # 检索时探测 10 个最近聚类桶
    quantizer = faiss.IndexFlatL2(dimension)

    t_build_start = time.perf_counter()
    ivf_index = faiss.IndexIVFFlat(quantizer, dimension, nlist, faiss.METRIC_L2)
    ivf_index.train(data)  # 必须先训练质心
    ivf_index.add(data)   # 再将向量分配并写入对应倒排桶
    ivf_build_ms = (time.perf_counter() - t_build_start) * 1000.0

    ivf_index.nprobe = nprobe
    ivf_dists, ivf_inds, ivf_search_ms = benchmark_search_ms(ivf_index, query_vectors, k)
    ivf_recall = recall_at_k(flat_inds, ivf_inds)
    print(f"is_trained: {ivf_index.is_trained}, ntotal: {ivf_index.ntotal}, nlist: {nlist}, nprobe: {ivf_index.nprobe}")
    print(f"构建耗时（train + add）: {ivf_build_ms:.2f} ms | 单次批量查询平均耗时: {ivf_search_ms:.4f} ms | Recall@{k}: {ivf_recall:.2%}")
    print(f"首条查询 Top-{k} 索引: {ivf_inds[0]}")

    # 3. HNSW 索引构建与检索（M 为最大连接数，efConstruction 为建图候选宽度）
    print("\n=== 3. HNSW 索引（分层可导航小世界图）===")
    m_neighbors = 32
    ef_construction = 80
    ef_search = 64

    t_build_start = time.perf_counter()
    hnsw_index = faiss.IndexHNSWFlat(dimension, m_neighbors, faiss.METRIC_L2)
    hnsw_index.hnsw.efConstruction = ef_construction
    hnsw_index.add(data)  # 逐点插入多层图并建立邻接边
    hnsw_build_ms = (time.perf_counter() - t_build_start) * 1000.0

    hnsw_index.hnsw.efSearch = ef_search
    hnsw_dists, hnsw_inds, hnsw_search_ms = benchmark_search_ms(hnsw_index, query_vectors, k)
    hnsw_recall = recall_at_k(flat_inds, hnsw_inds)
    print(f"is_trained: {hnsw_index.is_trained}, ntotal: {hnsw_index.ntotal}, M: {m_neighbors}, efConstruction: {ef_construction}, efSearch: {ef_search}")
    print(f"构建耗时（建图 + add）: {hnsw_build_ms:.2f} ms | 单次批量查询平均耗时: {hnsw_search_ms:.4f} ms | Recall@{k}: {hnsw_recall:.2%}")
    print(f"首条查询 Top-{k} 索引: {hnsw_inds[0]}")


if __name__ == "__main__":
    main()
