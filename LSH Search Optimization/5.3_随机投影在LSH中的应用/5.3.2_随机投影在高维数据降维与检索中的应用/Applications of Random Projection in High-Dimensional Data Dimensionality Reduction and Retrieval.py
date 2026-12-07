import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.random_projection import (
    GaussianRandomProjection,
    johnson_lindenstrauss_min_dim,
)


def evaluate_recall_at_k(
    db_high: np.ndarray,
    queries_high: np.ndarray,
    db_low: np.ndarray,
    queries_low: np.ndarray,
    k: int = 5,
    candidate_pool: int | None = None,
) -> tuple[float, float]:
    """
    计算低维空间直接检索的 Recall@k，以及“低维召回 candidate_pool 候选 -> 高维精排 Top-k”的 Recall@k。
    以高维精确 Euclidean 最近邻 Top-k 作为 ground truth。
    """
    n_db = db_high.shape[0]
    if candidate_pool is None:
        candidate_pool = k
    candidate_pool = min(max(candidate_pool, k), n_db)

    gt_nn = NearestNeighbors(n_neighbors=k, metric="euclidean").fit(db_high)
    _, gt_indices = gt_nn.kneighbors(queries_high)

    low_nn = NearestNeighbors(n_neighbors=candidate_pool, metric="euclidean").fit(db_low)
    _, cand_indices = low_nn.kneighbors(queries_low)

    # 1. 直接取低维 Top-k 的召回率
    direct_recalls = []
    # 2. 先取低维 candidate_pool 个候选，再用高维精确距离重排取 Top-k 的召回率
    rerank_recalls = []

    for q_idx in range(queries_high.shape[0]):
        gt_set = set(gt_indices[q_idx].tolist())

        direct_top_k = cand_indices[q_idx, :k].tolist()
        direct_recalls.append(len(gt_set.intersection(direct_top_k)) / k)

        cands = cand_indices[q_idx]
        cand_dists = np.linalg.norm(db_high[cands] - queries_high[q_idx], axis=1)
        reranked_top_k = cands[np.argsort(cand_dists)[:k]].tolist()
        rerank_recalls.append(len(gt_set.intersection(reranked_top_k)) / k)

    return float(np.mean(direct_recalls)), float(np.mean(rerank_recalls))


def main() -> None:
    rng = np.random.default_rng(42)

    num_points = 2000
    num_queries = 100
    high_dim = 200
    top_k = 5
    candidate_m = 50

    # 生成高维数据库向量与查询向量
    db_high = rng.random((num_points, high_dim))
    queries_high = rng.random((num_queries, high_dim))

    jl_ref_dim = johnson_lindenstrauss_min_dim(n_samples=num_points, eps=0.2)
    print(f"数据库规模 N={num_points}, 原始维度 D={high_dim}, 查询数 Q={num_queries}")
    print(f"参考 JL 维度下界 (eps=0.2, delta=0.1): {jl_ref_dim}\n")

    # 1. 观察不同降维维度下的检索召回率
    print("--- 不同降维维度 k 下的 Top-5 召回率 ---")
    for k_dim in [16, 32, 64, 128]:
        transformer = GaussianRandomProjection(n_components=k_dim, random_state=42)
        db_low = transformer.fit_transform(db_high)
        queries_low = transformer.transform(queries_high)

        direct_r, rerank_r = evaluate_recall_at_k(
            db_high=db_high,
            queries_high=queries_high,
            db_low=db_low,
            queries_low=queries_low,
            k=top_k,
            candidate_pool=candidate_m,
        )
        print(
            f"k = {k_dim:3d} | 低维直接 Top-{top_k} 召回率: {direct_r * 100:5.2f}% | "
            f"低维初筛 {candidate_m} + 高维精排 Top-{top_k} 召回率: {rerank_r * 100:5.2f}%"
        )

    # 2. 展示单个查询点的具体近邻对比（k = 64）
    demo_k = 64
    transformer_demo = GaussianRandomProjection(n_components=demo_k, random_state=42)
    db_low_demo = transformer_demo.fit_transform(db_high)
    q_low_demo = transformer_demo.transform(queries_high[:1])

    gt_nn = NearestNeighbors(n_neighbors=top_k, metric="euclidean").fit(db_high)
    gt_dists, gt_idx = gt_nn.kneighbors(queries_high[:1])

    low_nn = NearestNeighbors(n_neighbors=top_k, metric="euclidean").fit(db_low_demo)
    low_dists, low_idx = low_nn.kneighbors(q_low_demo)

    print(f"\n--- 单查询示例 (k={demo_k}, Top-{top_k}) ---")
    print("高维精确最近邻 (索引, 距离):", list(zip(gt_idx[0].tolist(), np.round(gt_dists[0], 4).tolist())))
    print("低维投影最近邻 (索引, 距离):", list(zip(low_idx[0].tolist(), np.round(low_dists[0], 4).tolist())))


if __name__ == "__main__":
    main()
