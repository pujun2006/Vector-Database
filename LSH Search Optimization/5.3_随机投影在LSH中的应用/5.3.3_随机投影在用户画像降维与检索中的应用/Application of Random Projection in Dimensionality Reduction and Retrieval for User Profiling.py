import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.random_projection import (
    GaussianRandomProjection,
    SparseRandomProjection,
    johnson_lindenstrauss_min_dim,
)


def generate_mock_user_profiles(
    num_users: int,
    dim: int,
    num_clusters: int = 8,
    sparsity_mask_prob: float = 0.7,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """
    模拟用户画像特征：包含潜在兴趣簇结构、稀疏零值掩码以及不同量纲的连续行为特征。
    """
    if rng is None:
        rng = np.random.default_rng(42)

    cluster_centers = rng.normal(loc=0.0, scale=1.5, size=(num_clusters, dim))
    cluster_ids = rng.integers(0, num_clusters, size=num_users)

    profiles = cluster_centers[cluster_ids] + rng.normal(loc=0.0, scale=0.6, size=(num_users, dim))
    # 模拟部分特征稀疏缺失/未激活
    zero_mask = rng.random(size=(num_users, dim)) < sparsity_mask_prob
    profiles[zero_mask] = 0.0
    # 模拟非负偏好/频次类特征，并对部分维度放大尺度以体现量纲差异
    profiles = np.clip(profiles, a_min=0.0, a_max=None)
    profiles[:, : dim // 5] *= 10.0
    return profiles


def evaluate_user_retrieval(
    db_high: np.ndarray,
    queries_high: np.ndarray,
    db_low: np.ndarray,
    queries_low: np.ndarray,
    top_k: int = 5,
    candidate_m: int = 50,
) -> tuple[float, float]:
    """
    计算相似用户检索的 Recall@top_k：
    1) 低维空间直接取 Top-k
    2) 低维初筛 candidate_m 个相似用户 -> 用原始高维画像精确距离重排取 Top-k
    """
    n_db = db_high.shape[0]
    candidate_m = min(max(candidate_m, top_k), n_db)

    gt_nn = NearestNeighbors(n_neighbors=top_k, metric="euclidean").fit(db_high)
    _, gt_indices = gt_nn.kneighbors(queries_high)

    low_nn = NearestNeighbors(n_neighbors=candidate_m, metric="euclidean").fit(db_low)
    _, cand_indices = low_nn.kneighbors(queries_low)

    direct_recalls = []
    rerank_recalls = []

    for q_idx in range(queries_high.shape[0]):
        gt_set = set(gt_indices[q_idx].tolist())

        direct_k = cand_indices[q_idx, :top_k].tolist()
        direct_recalls.append(len(gt_set.intersection(direct_k)) / top_k)

        cands = cand_indices[q_idx]
        dists = np.linalg.norm(db_high[cands] - queries_high[q_idx], axis=1)
        reranked_k = cands[np.argsort(dists)[:top_k]].tolist()
        rerank_recalls.append(len(gt_set.intersection(reranked_k)) / top_k)

    return float(np.mean(direct_recalls)), float(np.mean(rerank_recalls))


def main() -> None:
    rng = np.random.default_rng(42)

    num_users = 5000
    num_target_users = 100
    original_dim = 300
    top_k = 5
    candidate_m = 60

    # 1. 生成用户画像库与目标用户画像
    raw_profiles = generate_mock_user_profiles(num_users, original_dim, rng=rng)
    raw_targets = generate_mock_user_profiles(num_target_users, original_dim, rng=rng)

    # 2. 特征标准化（仅在用户库上 fit，防止不同量纲特征主导距离）
    scaler = StandardScaler()
    profiles_scaled = scaler.fit_transform(raw_profiles)
    targets_scaled = scaler.transform(raw_targets)

    jl_ref = johnson_lindenstrauss_min_dim(n_samples=num_users, eps=0.2)
    print(f"用户库规模: {num_users}, 目标查询用户数: {num_target_users}, 原始维度: {original_dim}")
    print(f"参考 JL 维度下界 (eps=0.2, delta=0.1): {jl_ref}\n")

    # 3. 对比不同降维维度与稀疏投影的召回率表现
    print("--- 不同降维维度下的相似用户检索 Recall@5 ---")
    for k_dim in [24, 48, 96, 160]:
        grp = GaussianRandomProjection(n_components=k_dim, random_state=42)
        db_gauss_low = grp.fit_transform(profiles_scaled)
        q_gauss_low = grp.transform(targets_scaled)

        d_recall, r_recall = evaluate_user_retrieval(
            db_high=profiles_scaled,
            queries_high=targets_scaled,
            db_low=db_gauss_low,
            queries_low=q_gauss_low,
            top_k=top_k,
            candidate_m=candidate_m,
        )
        print(
            f"高斯投影 k={k_dim:3d} | 直接 Top-{top_k} 召回率: {d_recall * 100:5.2f}% | "
            f"初筛 {candidate_m} + 高维精排 Top-{top_k} 召回率: {r_recall * 100:5.2f}%"
        )

    # 4. 稀疏随机投影示例（适合高维稀疏用户特征）
    sparse_k = 96
    srp = SparseRandomProjection(n_components=sparse_k, random_state=42)
    db_sparse_low = srp.fit_transform(profiles_scaled)
    q_sparse_low = srp.transform(targets_scaled)
    s_direct, s_rerank = evaluate_user_retrieval(
        db_high=profiles_scaled,
        queries_high=targets_scaled,
        db_low=db_sparse_low,
        queries_low=q_sparse_low,
        top_k=top_k,
        candidate_m=candidate_m,
    )
    print(
        f"稀疏投影 k={sparse_k:3d} | 直接 Top-{top_k} 召回率: {s_direct * 100:5.2f}% | "
        f"初筛 {candidate_m} + 高维精排 Top-{top_k} 召回率: {s_rerank * 100:5.2f}%"
    )

    # 5. 输出单个目标用户的相似用户检索结果（k=96）
    grp_demo = GaussianRandomProjection(n_components=sparse_k, random_state=42)
    db_demo = grp_demo.fit_transform(profiles_scaled)
    q_demo = grp_demo.transform(targets_scaled[:1])

    gt_nn = NearestNeighbors(n_neighbors=top_k, metric="euclidean").fit(profiles_scaled)
    gt_dists, gt_idx = gt_nn.kneighbors(targets_scaled[:1])

    low_nn = NearestNeighbors(n_neighbors=top_k, metric="euclidean").fit(db_demo)
    low_dists, low_idx = low_nn.kneighbors(q_demo)

    print(f"\n--- 目标用户 0 最相似的 {top_k} 名用户对比 (k={sparse_k}) ---")
    print("高维精确距离 Top-5 (用户ID, 距离):", list(zip(gt_idx[0].tolist(), np.round(gt_dists[0], 4).tolist())))
    print("低维投影距离 Top-5 (用户ID, 距离):", list(zip(low_idx[0].tolist(), np.round(low_dists[0], 4).tolist())))


if __name__ == "__main__":
    main()
