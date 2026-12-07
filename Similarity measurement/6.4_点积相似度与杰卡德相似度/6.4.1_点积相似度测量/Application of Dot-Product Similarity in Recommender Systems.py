import numpy as np


def generate_user_item_data(
    user_count: int,
    item_count: int,
    dimensions: int,
    normalize: bool = False,
    popularity_scale: float = 1.5,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """
    生成用户与物品特征向量。
    - 当 normalize=False 时，通过 popularity_scale 为部分物品赋予更大特征模长（模拟热门/高权重物品），
      从而体现点积相似度对“方向匹配度 + 向量模长”的双重刻画。
    - 当 normalize=True 时，对向量做 L2 归一化，此时点积数值等价于余弦相似度。
    """
    if user_count <= 0 or item_count <= 0 or dimensions <= 0:
        raise ValueError("user_count、item_count 和 dimensions 必须为正整数")

    rng = np.random.default_rng(seed)
    users = rng.random((user_count, dimensions), dtype=np.float64)
    items = rng.random((item_count, dimensions), dtype=np.float64)

    if normalize:
        user_norms = np.linalg.norm(users, axis=1, keepdims=True)
        item_norms = np.linalg.norm(items, axis=1, keepdims=True)
        users = np.divide(users, user_norms, out=np.zeros_like(users), where=user_norms > 1e-12)
        items = np.divide(items, item_norms, out=np.zeros_like(items), where=item_norms > 1e-12)
    else:
        # 模拟物品侧先验热度/权重差异（前 20% 物品模长放大）
        hot_count = max(1, item_count // 5)
        item_scales = np.ones((item_count, 1), dtype=np.float64)
        item_scales[:hot_count] = popularity_scale
        items = items * item_scales

    return users, items


def calculate_user_item_scores(users: np.ndarray, items: np.ndarray) -> np.ndarray:
    """
    计算用户与所有物品的点积相似度矩阵: score(u, i) = u · v_i
    返回形状为 (user_count, item_count) 的得分矩阵。
    """
    u_mat = np.asarray(users, dtype=np.float64)
    i_mat = np.asarray(items, dtype=np.float64)

    if u_mat.ndim != 2 or i_mat.ndim != 2:
        raise ValueError("users 和 items 必须是二维矩阵")
    if u_mat.shape[1] != i_mat.shape[1]:
        raise ValueError(f"用户与物品向量维度不一致: {u_mat.shape[1]} vs {i_mat.shape[1]}")

    return u_mat @ i_mat.T


def generate_recommendations(
    scores: np.ndarray,
    top_k: int = 5,
    seen_mask: np.ndarray | None = None,
) -> dict[str, list[tuple[int, float]]]:
    """
    根据点积得分矩阵为每位用户生成 Top-K 推荐列表。
    支持传入 seen_mask（布尔矩阵，True 表示已曝光/已交互物品）进行过滤。
    """
    score_mat = np.asarray(scores, dtype=np.float64)
    if score_mat.ndim != 2:
        raise ValueError("scores 必须是二维得分矩阵")
    if top_k <= 0:
        raise ValueError("top_k 必须为正整数")

    working_scores = score_mat.copy()
    if seen_mask is not None:
        mask = np.asarray(seen_mask, dtype=bool)
        if mask.shape != working_scores.shape:
            raise ValueError(f"seen_mask 形状 {mask.shape} 与 scores {working_scores.shape} 不匹配")
        working_scores[mask] = -np.inf

    k = min(top_k, working_scores.shape[1])
    recommendations: dict[str, list[tuple[int, float]]] = {}

    for user_idx, user_scores in enumerate(working_scores):
        # 按得分降序排列取 Top-K
        top_indices = np.argsort(user_scores)[-k:][::-1]
        recommendations[f"User_{user_idx + 1}"] = [
            (int(item_idx), float(user_scores[item_idx])) for item_idx in top_indices
        ]

    return recommendations


if __name__ == "__main__":
    USER_COUNT = 5
    ITEM_COUNT = 10
    DIMENSIONS = 4
    TOP_K = 3

    # 1. 原始点积场景（保留向量模长/热度信号）
    users_raw, items_raw = generate_user_item_data(
        user_count=USER_COUNT,
        item_count=ITEM_COUNT,
        dimensions=DIMENSIONS,
        normalize=False,
        popularity_scale=1.6,
        seed=42,
    )
    scores_raw = calculate_user_item_scores(users_raw, items_raw)

    # 模拟已交互物品过滤（例如 User_1 已看过 Item 0）
    seen = np.zeros_like(scores_raw, dtype=bool)
    seen[0, 0] = True
    recs_raw = generate_recommendations(scores_raw, top_k=TOP_K, seen_mask=seen)

    # 2. L2 归一化点积场景（等价于余弦相似度，仅看方向夹角）
    users_norm, items_norm = generate_user_item_data(
        user_count=USER_COUNT,
        item_count=ITEM_COUNT,
        dimensions=DIMENSIONS,
        normalize=True,
        seed=42,
    )
    scores_norm = calculate_user_item_scores(users_norm, items_norm)
    recs_norm = generate_recommendations(scores_norm, top_k=TOP_K)

    print("【原始点积打分】Top-3 推荐结果:")
    for user, recs in recs_raw.items():
        formatted = ", ".join([f"Item_{idx}(score={val:.4f})" for idx, val in recs])
        print(f"  {user}: {formatted}")

    print("\n【归一化点积 / 余弦相似度】Top-3 推荐结果:")
    for user, recs in recs_norm.items():
        formatted = ", ".join([f"Item_{idx}(sim={val:.4f})" for idx, val in recs])
        print(f"  {user}: {formatted}")
