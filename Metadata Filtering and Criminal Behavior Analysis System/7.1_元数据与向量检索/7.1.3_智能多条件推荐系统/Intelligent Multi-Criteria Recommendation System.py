from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class RecommendationQuery:
    """多条件推荐查询请求。"""
    query_vector: np.ndarray
    price_range: Optional[Tuple[float, float]] = None
    preferred_brand: Optional[str] = None
    min_rating: float = 0.0
    top_k: int = 5
    weights: Tuple[float, float, float, float] = (0.45, 0.25, 0.15, 0.15)
    # 权重顺序：(语义相似度, 评价得分, 价格区间贴合度, 品牌偏好得分)


def _min_max_normalize(series: pd.Series) -> pd.Series:
    """安全归一化到 [0, 1]，常数列返回 0.5。"""
    s = pd.to_numeric(series, errors="coerce").astype(float)
    s_min, s_max = s.min(), s.max()
    if pd.isna(s_min) or pd.isna(s_max) or np.isclose(s_max, s_min):
        return pd.Series(0.5, index=series.index, dtype=float)
    return (s - s_min) / (s_max - s_min)


def _compute_price_fit_score(
    prices: pd.Series,
    price_range: Optional[Tuple[float, float]],
) -> pd.Series:
    """
    计算价格区间贴合度（区间内得 1.0，超出区间按偏离程度衰减到 [0, 1)）。
    """
    p = pd.to_numeric(prices, errors="coerce").astype(float)
    if price_range is None:
        return pd.Series(0.5, index=prices.index, dtype=float)

    low, high = price_range
    if low > high:
        raise ValueError("price_range 下限不能大于上限")

    span = max(high - low, 1.0)
    scores = np.ones(len(p), dtype=float)

    below_mask = p < low
    above_mask = p > high

    scores[below_mask] = np.clip(1.0 - (low - p[below_mask]) / span, 0.0, 1.0)
    scores[above_mask] = np.clip(1.0 - (p[above_mask] - high) / span, 0.0, 1.0)
    return pd.Series(scores, index=prices.index, dtype=float)


def recommend_items(
    items_df: pd.DataFrame,
    query: RecommendationQuery,
    enable_fallback: bool = True,
) -> pd.DataFrame:
    """
    多条件智能推荐核心流程：
    1. 计算语义向量相似度
    2. 执行硬条件过滤（最低评分 + 可选严格价格区间）
    3. 若结果为空且允许降级，放宽价格硬约束并依靠价格贴合度软打分
    4. 多维特征归一化与加权排序
    """
    if items_df.empty:
        return items_df.copy()

    df = items_df.copy()

    # 1. 语义相似度计算
    q_vec = np.asarray(query.query_vector, dtype=np.float32)
    if q_vec.ndim == 1:
        q_vec = q_vec.reshape(1, -1)

    item_vecs = np.vstack(df["vector"].to_numpy()).astype(np.float32)
    if q_vec.shape[1] != item_vecs.shape[1]:
        raise ValueError("query_vector 与商品向量维度不一致")

    raw_sim = cosine_similarity(q_vec, item_vecs)[0]
    df["cosine_similarity"] = np.clip(raw_sim, 0.0, 1.0)

    # 2. 硬条件过滤
    mask = pd.to_numeric(df["rating"], errors="coerce") >= query.min_rating
    if query.price_range is not None:
        low, high = query.price_range
        mask = mask & (df["price"] >= low) & (df["price"] <= high)

    candidates = df.loc[mask].copy()
    used_fallback = False

    # 3. 兜底策略：条件过严无命中时，保留最低评分门槛，放宽价格硬限制
    if candidates.empty and enable_fallback:
        used_fallback = True
        fallback_mask = pd.to_numeric(df["rating"], errors="coerce") >= query.min_rating
        candidates = df.loc[fallback_mask].copy()
        if candidates.empty:
            candidates = df.copy()

    if candidates.empty:
        candidates["score"] = pd.Series(dtype=float)
        candidates["fallback_used"] = pd.Series(dtype=bool)
        return candidates

    # 4. 多维度特征归一化与偏好得分
    w_sim, w_rating, w_price, w_brand = query.weights
    rating_norm = _min_max_normalize(candidates["rating"])
    price_fit = _compute_price_fit_score(candidates["price"], query.price_range)

    if query.preferred_brand:
        brand_score = (candidates["brand"] == query.preferred_brand).astype(float)
    else:
        brand_score = pd.Series(0.5, index=candidates.index, dtype=float)

    candidates["price_fit_score"] = price_fit
    candidates["brand_score"] = brand_score
    candidates["score"] = (
        w_sim * candidates["cosine_similarity"]
        + w_rating * rating_norm
        + w_price * price_fit
        + w_brand * brand_score
    )
    candidates["fallback_used"] = used_fallback

    ranked = candidates.sort_values(
        by=["score", "cosine_similarity", "item_id"],
        ascending=[False, False, True],
        kind="mergesort",
    )
    return ranked.head(query.top_k).reset_index(drop=True)


if __name__ == "__main__":
    data = {
        "item_id": [101, 102, 103, 104],
        "description": [
            "无线耳机，降噪功能强",
            "智能手表，运动追踪功能",
            "无线耳机，续航时间长",
            "智能手表，健康监测功能",
        ],
        "vector": [
            [0.23, 0.54, 0.12],
            [0.35, 0.40, 0.50],
            [0.25, 0.60, 0.10],
            [0.33, 0.42, 0.48],
        ],
        "price": [899, 1299, 799, 1199],
        "brand": ["BrandA", "BrandB", "BrandA", "BrandC"],
        "rating": [4.5, 4.8, 4.2, 4.6],
    }
    items_df = pd.DataFrame(data)

    query = RecommendationQuery(
        query_vector=np.array([[0.30, 0.40, 0.45]]),
        price_range=(1000, 1300),
        preferred_brand="BrandB",
        min_rating=4.5,
        top_k=5,
    )

    results = recommend_items(items_df, query)
    display_cols = [
        "item_id",
        "description",
        "price",
        "brand",
        "rating",
        "cosine_similarity",
        "price_fit_score",
        "brand_score",
        "score",
        "fallback_used",
    ]
    print("推荐结果:")
    print(results[display_cols].to_string(index=False))
