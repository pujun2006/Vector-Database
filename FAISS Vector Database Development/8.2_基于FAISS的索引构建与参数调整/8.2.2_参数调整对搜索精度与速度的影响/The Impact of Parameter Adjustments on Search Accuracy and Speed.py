import time
import numpy as np
import faiss


def recall_at_k(ground_truth: np.ndarray, predicted: np.ndarray) -> float:
    """计算相对于精确暴力检索（Flat）的平均 Recall@K。"""
    scores = []
    for gt_row, pred_row in zip(ground_truth, predicted):
        gt_set = set(gt_row[gt_row != -1].tolist())
        if not gt_set:
            continue
        pred_set = set(pred_row[pred_row != -1].tolist())
        scores.append(len(gt_set & pred_set) / len(gt_set))
    return float(np.mean(scores)) if scores else 0.0


def measure_search_ms(index: faiss.Index, queries: np.ndarray, k: int, repeats: int = 30) -> tuple[np.ndarray, float]:
    """预热后多次执行检索，返回索引矩阵与单次批量查询平均耗时（毫秒）。"""
    index.search(queries, k)  # 预热
    t0 = time.perf_counter()
    inds = np.empty((queries.shape[0], k), dtype=np.int64)
    for _ in range(repeats):
        _, inds = index.search(queries, k)
    avg_ms = ((time.perf_counter() - t0) / repeats) * 1000.0
    return inds, avg_ms


def main() -> None:
    rng = np.random.default_rng(42)
    dimension = 128
    num_vectors = 10000
    num_queries = 20  # 多条查询能让延迟与 Recall@K 统计更稳定
    k = 5

    data = np.ascontiguousarray(rng.random((num_vectors, dimension), dtype=np.float32))
    query_vectors = np.ascontiguousarray(rng.random((num_queries, dimension), dtype=np.float32))

    # 0. 计算精确检索真值（Ground Truth）
    flat_index = faiss.IndexFlatL2(dimension)
    flat_index.add(data)
    gt_indices, flat_ms = measure_search_ms(flat_index, query_vectors, k)
    print(f"[基准 Flat] 精确召回 = 100.00%, 单次批量查询平均耗时 = {flat_ms:.4f} ms")

    # 1. IVF 参数调整测试（nlist 影响划分与建库；nprobe 影响查询桶数、召回与延迟）
    print("\n=== IVF 索引参数调整测试 ===")
    nlist_values = [10, 100, 500]
    nprobe_values = [1, 10, 50]

    for nlist in nlist_values:
        quantizer = faiss.IndexFlatL2(dimension)
        t_build = time.perf_counter()
        ivf_index = faiss.IndexIVFFlat(quantizer, dimension, nlist, faiss.METRIC_L2)
        ivf_index.train(data)
        ivf_index.add(data)
        build_ms = (time.perf_counter() - t_build) * 1000.0

        print(f"\n[nlist={nlist}] 建库耗时（train+add）: {build_ms:.2f} ms")
        for raw_nprobe in nprobe_values:
            effective_nprobe = min(raw_nprobe, nlist)
            ivf_index.nprobe = effective_nprobe
            pred_inds, search_ms = measure_search_ms(ivf_index, query_vectors, k)
            rec = recall_at_k(gt_indices, pred_inds)
            note = "（已截断至 nlist）" if raw_nprobe > nlist else ""
            print(
                f"  nprobe={effective_nprobe}{note} | "
                f"Recall@{k}={rec:.2%} | "
                f"平均查询耗时={search_ms:.4f} ms"
            )

    # 2. HNSW 参数调整测试（M 为最大连接数，efConstruction 为建图宽度，efSearch 为查询宽度）
    print("\n=== HNSW 索引参数调整测试 ===")
    m_neighbors = 16
    ef_construction_values = [16, 32, 64]
    ef_search_values = [10, 30, 50]

    for ef_construction in ef_construction_values:
        t_build = time.perf_counter()
        hnsw_index = faiss.IndexHNSWFlat(dimension, m_neighbors, faiss.METRIC_L2)
        hnsw_index.hnsw.efConstruction = ef_construction
        hnsw_index.add(data)
        build_ms = (time.perf_counter() - t_build) * 1000.0

        print(f"\n[M={m_neighbors}, efConstruction={ef_construction}] 建图耗时: {build_ms:.2f} ms")
        for ef_search in ef_search_values:
            hnsw_index.hnsw.efSearch = ef_search
            pred_inds, search_ms = measure_search_ms(hnsw_index, query_vectors, k)
            rec = recall_at_k(gt_indices, pred_inds)
            print(
                f"  efSearch={ef_search} | "
                f"Recall@{k}={rec:.2%} | "
                f"平均查询耗时={search_ms:.4f} ms"
            )


if __name__ == "__main__":
    main()
