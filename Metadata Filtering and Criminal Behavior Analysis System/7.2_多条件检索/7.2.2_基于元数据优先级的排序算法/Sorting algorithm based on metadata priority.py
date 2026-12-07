from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class HotelPriorityQuery:
    """酒店检索与元数据优先级排序配置。"""
    query_vector: np.ndarray
    price_range: Optional[Tuple[float, float]] = None
    min_rating: Optional[float] = None
    max_distance: Optional[float] = None
    preferred_facilities: Dict[str, str] = field(default_factory=dict)
    # 元数据优先级等级（数值越高优先级越高，用于动态调节排序权重）
    metadata_priority: Dict[str, int] = field(
        default_factory=lambda: {
            "rating": 3,
            "price": 2,
            "distance": 1,
            "facilities": 2,
        }
    )
    similarity_weight: float = 0.50
    metadata_total_weight: float = 0.50
    top_k: int = 5


def _safe_norm(series: pd.Series) -> pd.Series:
    """将数值列安全归一化到 [0, 1]；若无差异则返回 0.5。"""
    s = pd.to_numeric(series, errors="coerce").astype(float)
    s_min, s_max = s.min(), s.max()
    if pd.isna(s_min) or pd.isna(s_max) or np.isclose(s_max, s_min):
        return pd.Series(0.5, index=series.index, dtype=float)
    return (s - s_min) / (s_max - s_min)


def _price_range_score(
    prices: pd.Series,
    price_range: Optional[Tuple[float, float]],
) -> pd.Series:
    """
    计算价格与预算区间的贴合度 [0, 1]：
    - 预算区间内得 1.0
    - 超出区间按偏离幅度线性衰减
    - 未指定预算区间时，价格越低得分越高
    """
    p = pd.to_numeric(prices, errors="coerce").astype(float)
    if price_range is None:
        return 1.0 - _safe_norm(p)

    low, high = price_range
    if low > high:
        raise ValueError("price_range 下限不能大于上限")

    span = max(high - low, 1.0)
    scores = np.ones(len(p), dtype=float)
    below = p < low
    above = p > high
    scores[below] = np.clip(1.0 - (low - p[below]) / span, 0.0, 1.0)
    scores[above] = np.clip(1.0 - (p[above] - high) / span, 0.0, 1.0)
    return pd.Series(scores, index=prices.index, dtype=float)


def _facility_score(df: pd.DataFrame, preferred_facilities: Dict[str, str]) -> pd.Series:
    """计算设施偏好匹配比例 [0, 1]。"""
    if not preferred_facilities:
        return pd.Series(0.5, index=df.index, dtype=float)

    matched = pd.Series(0.0, index=df.index, dtype=float)
    valid_keys = [k for k in preferred_facilities if k in df.columns]
    if not valid_keys:
        return pd.Series(0.5, index=df.index, dtype=float)

    for col in valid_keys:
        matched += (df[col] == preferred_facilities[col]).astype(float)
    return matched / len(valid_keys)


def _normalize_priority_weights(
    priority_map: Dict[str, int],
    total_budget: float,
) -> Dict[str, float]:
    """根据元数据优先级等级分配各元数据维度的排序权重。"""
    keys = ["rating", "price", "distance", "facilities"]
    raw = {k: max(0, int(priority_map.get(k, 0))) for k in keys}
    total_prio = sum(raw.values())
    if total_prio == 0:
        return {k: total_budget / len(keys) for k in keys}
    return {k: total_budget * (raw[k] / total_prio) for k in keys}


def _filter_hotels(
    df: pd.DataFrame,
    query: HotelPriorityQuery,
    strict_distance: bool = True,
) -> pd.DataFrame:
    """执行硬性门槛过滤（评分下限与可选距离上限）。"""
    mask = pd.Series(True, index=df.index)
    if query.min_rating is not None:
        mask &= pd.to_numeric(df["rating"], errors="coerce") >= query.min_rating
    if strict_distance and query.max_distance is not None:
        mask &= pd.to_numeric(df["distance"], errors="coerce") <= query.max_distance
    return df.loc[mask].copy()


def rank_hotels_by_metadata_priority(
    hotels_df: pd.DataFrame,
    query: HotelPriorityQuery,
) -> pd.DataFrame:
    """
    基于元数据优先级的酒店排序流程：
    1. 计算语义向量相似度
    2. 执行硬门槛过滤，若无结果则按优先级放宽距离约束兜底
    3. 按元数据优先级动态分配权重并计算综合得分
    4. 稳定排序输出 Top-K
    """
    if hotels_df.empty:
        return hotels_df.copy()

    df = hotels_df.copy()

    # 1. 语义相似度
    q_vec = np.asarray(query.query_vector, dtype=np.float32)
    if q_vec.ndim == 1:
        q_vec = q_vec.reshape(1, -1)

    hotel_vecs = np.vstack(df["vector"].to_numpy()).astype(np.float32)
    if q_vec.shape[1] != hotel_vecs.shape[1]:
        raise ValueError("query_vector 与酒店向量维度不一致")

    sim = cosine_similarity(q_vec, hotel_vecs)[0]
    df["cosine_similarity"] = np.clip(sim, 0.0, 1.0)

    # 2. 硬条件过滤 + 降级兜底
    fallback_used = False
    candidates = _filter_hotels(df, query, strict_distance=True)
    if candidates.empty:
        fallback_used = True
        candidates = _filter_hotels(df, query, strict_distance=False)
        if candidates.empty:
            candidates = df.copy()

    # 3. 各元数据子得分与优先级加权
    rating_s = _safe_norm(candidates["rating"])
    price_s = _price_range_score(candidates["price"], query.price_range)
    distance_s = 1.0 - _safe_norm(candidates["distance"])
    facility_s = _facility_score(candidates, query.preferred_facilities)

    meta_weights = _normalize_priority_weights(
        query.metadata_priority,
        query.metadata_total_weight,
    )

    candidates["price_fit_score"] = price_s
    candidates["facility_score"] = facility_s
    candidates["metadata_score"] = (
        rating_s * meta_weights["rating"]
        + price_s * meta_weights["price"]
        + distance_s * meta_weights["distance"]
        + facility_s * meta_weights["facilities"]
    )
    candidates["score"] = (
        query.similarity_weight * candidates["cosine_similarity"]
        + candidates["metadata_score"]
    )
    candidates["fallback_used"] = fallback_used

    # 4. 稳定排序
    ranked = candidates.sort_values(
        by=["score", "metadata_score", "cosine_similarity", "hotel_id"],
        ascending=[False, False, False, True],
        kind="mergesort",
    )
    return ranked.head(query.top_k).reset_index(drop=True)


if __name__ == "__main__":
    data = {
        "hotel_id": [1, 2, 3, 4, 5],
        "description": ["豪华海景酒店", "商务快捷酒店", "亲子度假酒店", "精品山景民宿", "豪华城市酒店"],
        "vector": [
            [0.3, 0.4, 0.2],
            [0.2, 0.1, 0.3],
            [0.4, 0.3, 0.5],
            [0.1, 0.2, 0.4],
            [0.5, 0.4, 0.3],
        ],
        "price": [800, 400, 1000, 600, 1200],
        "rating": [4.5, 4.0, 4.8, 4.2, 4.7],
        "distance": [2.0, 5.0, 1.5, 3.5, 4.0],
        "pool": ["是", "否", "是", "否", "是"],
        "wifi": ["是", "是", "是", "否", "是"],
    }
    hotels_df = pd.DataFrame(data)

    query = HotelPriorityQuery(
        query_vector=np.array([[0.3, 0.4, 0.3]]),
        price_range=(600, 1000),
        min_rating=4.2,
        max_distance=3.0,
        preferred_facilities={"pool": "是", "wifi": "是"},
        metadata_priority={
            "rating": 3,
            "price": 2,
            "distance": 1,
            "facilities": 2,
        },
        top_k=5,
    )

    results = rank_hotels_by_metadata_priority(hotels_df, query)
    cols = [
        "hotel_id",
        "description",
        "price",
        "rating",
        "distance",
        "cosine_similarity",
        "price_fit_score",
        "facility_score",
        "metadata_score",
        "score",
        "fallback_used",
    ]
    print("基于元数据优先级的酒店推荐结果:")
    print(results[cols].to_string(index=False))
