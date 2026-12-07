import numpy as np


def generate_user_item_matrix(
    user_count: int,
    item_count: int,
    zero_ratio: float = 0.7,
    seed: int | None = 42,
) -> np.ndarray:
    """
    构造二值用户-物品隐式交互矩阵（1 表示已交互/喜欢，0 表示未交互）。
    :param user_count: 用户数量
    :param item_count: 物品数量
    :param zero_ratio: 目标零元素比例，范围 [0.0, 1.0)，例如 0.7 表示约 70% 为 0、30% 为 1
    :param seed: 随机种子
    :return: 形状为 (user_count, item_count) 的 int 数组
    """
    if user_count <= 0 or item_count <= 0:
        raise ValueError("user_count 和 item_count 必须为正整数")
    if not (0.0 <= zero_ratio < 1.0):
        raise ValueError("zero_ratio 必须在 [0.0, 1.0) 区间内")

    rng = np.random.default_rng(seed)
    # 当 zero_ratio=0.7 时，约 70% 概率为 0，约 30% 概率为 1
    interactions = rng.random((user_count, item_count)) >= zero_ratio
    return interactions.astype(np.int64)


def compute_jaccard_similarity_matrix(interaction_matrix: np.ndarray) -> np.ndarray:
    """
    计算二值用户-物品交互矩阵中任意两行（用户）之间的杰卡德相似度:
    J(u, v) = |I_u ∩ I_v| / |I_u ∪ I_v|
    对角线置为 0.0，避免用户将自己作为相似邻居。
    """
    mat = np.asarray(interaction_matrix, dtype=bool)
    if mat.ndim != 2:
        raise ValueError("interaction_matrix 必须是二维矩阵")

    user_count = mat.shape[0]
    sim_matrix = np.zeros((user_count, user_count), dtype=np.float64)

    for i in range(user_count):
        for j in range(i + 1, user_count):
            intersection = np.count_nonzero(mat[i] & mat[j])
            union = np.count_nonzero(mat[i] | mat[j])
            sim = (intersection / union) if union > 0 else 0.0
            sim_matrix[i, j] = sim
            sim_matrix[j, i] = sim

    return sim_matrix


def generate_user_recommendations(
    interaction_matrix: np.ndarray,
    similarity_matrix: np.ndarray,
    top_k: int = 2,
    neighbor_k: int = 2,
) -> dict[str, list[tuple[int, float]]]:
    """
    基于杰卡德相似度加权邻居交互得分，为每位用户生成 Top-K 未交互物品推荐。
    候选物品得分: score(u, item) = sum_{v in TopNeighbors(u)} J(u, v) * r_{v, item}
    """
    mat = np.asarray(interaction_matrix, dtype=np.float64)
    sim = np.asarray(similarity_matrix, dtype=np.float64)

    if mat.ndim != 2 or sim.ndim != 2:
        raise ValueError("interaction_matrix 和 similarity_matrix 必须是二维矩阵")
    user_count, item_count = mat.shape
    if sim.shape != (user_count, user_count):
        raise ValueError(f"similarity_matrix 形状 {sim.shape} 与用户数 {user_count} 不匹配")
    if top_k <= 0 or neighbor_k <= 0:
        raise ValueError("top_k 和 neighbor_k 必须为正整数")

    recommendations: dict[str, list[tuple[int, float]]] = {}

    for u in range(user_count):
        user_sim = sim[u].copy()
        user_sim[u] = -1.0  # 明确排除自身

        # 选出相似度最高的至多 neighbor_k 个正相关邻居
        candidate_neighbors = np.argsort(user_sim)[::-1]
        selected_neighbors = [
            int(v) for v in candidate_neighbors[: min(neighbor_k, user_count - 1)] if user_sim[v] > 0.0
        ]

        # 仅对用户尚未交互过的物品计算加权得分
        unseen_items = np.where(mat[u] == 0)[0]
        item_scores: dict[int, float] = {}

        for item_idx in unseen_items:
            weighted_sum = sum(float(user_sim[v]) * float(mat[v, item_idx]) for v in selected_neighbors)
            if weighted_sum > 0.0:
                item_scores[int(item_idx)] = weighted_sum

        sorted_items = sorted(item_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        recommendations[f"User_{u + 1}"] = sorted_items

    return recommendations


if __name__ == "__main__":
    USER_COUNT = 5
    ITEM_COUNT = 8
    ZERO_RATIO = 0.7  # 目标 70% 为 0（约 30% 非零交互）

    user_item_matrix = generate_user_item_matrix(
        user_count=USER_COUNT,
        item_count=ITEM_COUNT,
        zero_ratio=ZERO_RATIO,
        seed=42,
    )
    sim_matrix = compute_jaccard_similarity_matrix(user_item_matrix)
    recs = generate_user_recommendations(
        interaction_matrix=user_item_matrix,
        similarity_matrix=sim_matrix,
        top_k=2,
        neighbor_k=2,
    )

    actual_zero_ratio = 1.0 - (np.count_nonzero(user_item_matrix) / user_item_matrix.size)
    print(f"用户-物品交互矩阵（实际零比例: {actual_zero_ratio:.2%}）:\n{user_item_matrix}")
    print(f"\n用户间杰卡德相似度矩阵:\n{np.round(sim_matrix, 4)}")
    print("\n推荐结果（物品索引, 邻居相似度加权得分）:")
    for user, items in recs.items():
        print(f"  {user}: {items}")
