import time
from typing import Dict, List, Tuple
import faiss
import numpy as np


def generate_clustered_data(
    num_vectors: int,
    dimension: int,
    num_clusters: int = 50,
    seed: int = 42,
) -> np.ndarray:
    """生成带聚类结构的归一化/浮点向量数据，更贴近真实语义向量分布。"""
    rng = np.random.default_rng(seed)
    centers = rng.normal(0.0, 2.0, size=(num_clusters, dimension)).astype("float32")
    cluster_ids = rng.integers(0, num_clusters, size=num_vectors)
    noise = rng.normal(0.0, 0.35, size=(num_vectors, dimension)).astype("float32")
    data = centers[cluster_ids] + noise
    return data.astype("float32")


def compute_recall_at_k(ground_truth: np.ndarray, predicted: np.ndarray, k: int) -> float:
    """计算预测 Top-K 相对于精确最近邻真值的平均召回率。"""
    recalls: List[float] = []
    for gt_row, pred_row in zip(ground_truth[:, :k], predicted[:, :k]):
        gt_set = set(gt_row.tolist())
        pred_set = set(pred_row.tolist())
        recalls.append(len(gt_set & pred_set) / float(k))
    return float(np.mean(recalls))


def build_index(
    data: np.ndarray,
    index_type: str,
    n_list: int = 100,
    hnsw_m: int = 32,
    ef_construction: int = 80,
) -> Tuple[faiss.Index, float]:
    """构建指定类型的 FAISS 索引并返回建索引耗时（秒）。"""
    dim = data.shape[1]
    start = time.perf_counter()

    if index_type == "Flat":
        index = faiss.IndexFlatL2(dim)
        index.add(data)
    elif index_type == "IVF":
        quantizer = faiss.IndexFlatL2(dim)
        index = faiss.IndexIVFFlat(quantizer, dim, n_list, faiss.METRIC_L2)
        index.train(data)
        index.add(data)
    elif index_type == "HNSW":
        index = faiss.IndexHNSWFlat(dim, hnsw_m, faiss.METRIC_L2)
        index.hnsw.efConstruction = ef_construction
        index.add(data)
    else:
        raise ValueError(f"Unsupported index type: {index_type}")

    build_time = time.perf_counter() - start
    return index, build_time


def search_index(
    index: faiss.Index,
    queries: np.ndarray,
    k: int = 10,
    nprobe: int = 10,
    ef_search: int = 64,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """执行向量检索并返回平均单次查询耗时（毫秒）、距离与索引。"""
    if isinstance(index, faiss.IndexIVF):
        index.nprobe = nprobe
    if isinstance(index, faiss.IndexHNSWFlat):
        index.hnsw.efSearch = ef_search

    # 预热一次，减少首次调用开销对计时的干扰
    _ = index.search(queries[: min(5, len(queries))], k)

    start = time.perf_counter()
    distances, indices = index.search(queries, k)
    elapsed = time.perf_counter() - start
    avg_query_ms = (elapsed / len(queries)) * 1000.0
    return avg_query_ms, distances, indices


def evaluate_indexes(
    data: np.ndarray,
    queries: np.ndarray,
    k: int = 10,
    n_list: int = 100,
) -> List[Dict[str, object]]:
    """对比 Flat、IVF、HNSW 在建库耗时、查询延迟与 Recall@K 上的表现。"""
    exact_index, exact_build_s = build_index(data, "Flat")
    exact_query_ms, _, gt_indices = search_index(exact_index, queries, k=k)

    configs: List[Tuple[str, Dict[str, int]]] = [
        ("Flat", {}),
        ("IVF", {"nprobe": 1}),
        ("IVF", {"nprobe": 10}),
        ("HNSW", {"ef_search": 32}),
        ("HNSW", {"ef_search": 128}),
    ]

    reports: List[Dict[str, object]] = []
    for idx_type, params in configs:
        if idx_type == "Flat":
            index, build_s, query_ms, pred_indices = exact_index, exact_build_s, exact_query_ms, gt_indices
        else:
            index, build_s = build_index(data, idx_type, n_list=n_list)
            query_ms, _, pred_indices = search_index(
                index,
                queries,
                k=k,
                nprobe=params.get("nprobe", 10),
                ef_search=params.get("ef_search", 64),
            )

        recall = compute_recall_at_k(gt_indices, pred_indices, k=k)
        reports.append(
            {
                "name": f"{idx_type} {params}" if params else "Flat (Exact)",
                "build_s": build_s,
                "query_ms": query_ms,
                "recall@k": recall,
            }
        )

    return reports


def print_selection_guide() -> None:
    """输出常见索引选型参考原则。"""
    print("\n索引选型参考：")
    print("- Flat：数据量较小（如十万级以内）或要求 100% 精确召回时首选，无需训练、无精度损失。")
    print("- IVF：中大规模数据、关注建库/内存平衡且可接受可控召回率时适用，通过调大 nprobe 提升召回率。")
    print("- HNSW：追求低延迟与高召回、内存充足且查询吞吐要求高的场景首选，但构图内存开销较高。")


def main() -> None:
    dimension = 128
    num_vectors = 50000
    num_queries = 200
    top_k = 10

    data = generate_clustered_data(num_vectors=num_vectors, dimension=dimension, num_clusters=100)
    queries = generate_clustered_data(num_vectors=num_queries, dimension=dimension, num_clusters=100, seed=100)

    reports = evaluate_indexes(data, queries, k=top_k, n_list=100)

    print(f"{'Index Config':<26} | {'Build(s)':>9} | {'Query(ms)':>10} | {f'Recall@{top_k}':>10}")
    print("-" * 66)
    for row in reports:
        print(
            f"{str(row['name']):<26} | {row['build_s']:>9.4f} | {row['query_ms']:>10.4f} | {row['recall@k']:>10.4f}"
        )

    print_selection_guide()


if __name__ == "__main__":
    main()
