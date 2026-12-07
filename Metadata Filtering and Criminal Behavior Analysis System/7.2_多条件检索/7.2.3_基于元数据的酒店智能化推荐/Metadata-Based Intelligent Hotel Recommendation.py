from typing import Any, Dict, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler


def _compute_facility_match(df: pd.DataFrame, facilities: Optional[Dict[str, Any]]) -> pd.Series:
    """计算设施偏好匹配得分 [0, 1]。"""
    if not facilities:
        return pd.Series(0.5, index=df.index, dtype=float)

    valid_items = {k: v for k, v in facilities.items() if k in df.columns and v is not None}
    if not valid_items:
        return pd.Series(0.5, index=df.index, dtype=float)

    matched = pd.Series(0.0, index=df.index, dtype=float)
    for col, expected_val in valid_items.items():
        matched += (df[col] == expected_val).astype(float)
    return matched / len(valid_items)


def _apply_metadata_filters(
    df: pd.DataFrame,
    conditions: Dict[str, Any],
    strict: bool = True,
) -> pd.Series:
    """
    生成元数据布尔掩码：
    - strict=True：应用价格区间、最低评分、最大距离和设施要求
    - strict=False：降级放宽价格区间与距离上限，仅保留最低评分门槛
    """
    mask = pd.Series(True, index=df.index)

    min_rating = conditions.get("min_rating")
    if min_rating is not None:
        mask &= pd.to_numeric(df["rating"], errors="coerce") >= float(min_rating)

    if strict:
        price_range: Optional[Tuple[float, float]] = conditions.get("price_range")
        if price_range is not None:
            low, high = price_range
            if low > high:
                raise ValueError("price_range 下限不能大于上限")
            prices = pd.to_numeric(df["price"], errors="coerce")
            mask &= (prices >= low) & (prices <= high)

        max_distance = conditions.get("max_distance")
        if max_distance is not None:
            distances = pd.to_numeric(df["distance"], errors="coerce")
            mask &= distances <= float(max_distance)

        facilities: Optional[Dict[str, Any]] = conditions.get("facilities")
        if facilities:
            for col, expected_val in facilities.items():
                if col in df.columns and expected_val is not None:
                    mask &= df[col] == expected_val

    return mask


def recommend_hotels_by_metadata(
    hotels_df: pd.DataFrame,
    query_vector: np.ndarray,
    conditions: Dict[str, Any],
    weights: Dict[str, float],
    top_k: int = 5,
    enable_fallback: bool = True,
) -> pd.DataFrame:
    """
    结合语义向量相似度与元数据条件的酒店推荐函数。
    """
    if hotels_df.empty:
        return hotels_df.copy()

    df = hotels_df.copy()

    # 1. 计算语义相似度
    q_vec = np.asarray(query_vector, dtype=np.float32)
    if q_vec.ndim == 1:
        q_vec = q_vec.reshape(1, -1)
    item_vecs = np.vstack(df["vector"].to_numpy()).astype(np.float32)
    if q_vec.shape[1] != item_vecs.shape[1]:
        raise ValueError("query_vector 与酒店向量维度不一致")

    df["cosine_similarity"] = np.clip(cosine_similarity(q_vec, item_vecs)[0], 0.0, 1.0)

    # 2. 归一化数值元数据
    scaler = MinMaxScaler()
    df[["price_normalized", "rating_normalized", "distance_normalized"]] = scaler.fit_transform(
        df[["price", "rating", "distance"]].astype(float)
    )
    df["facility_score"] = _compute_facility_match(df, conditions.get("facilities"))

    # 3. 执行元数据过滤，必要时降级兜底
    mask = _apply_metadata_filters(df, conditions, strict=True)
    fallback_used = False

    if not mask.any() and enable_fallback:
        fallback_used = True
        mask = _apply_metadata_filters(df, conditions, strict=False)
        if not mask.any():
            mask = pd.Series(True, index=df.index)

    candidates = df.loc[mask].copy()
    if candidates.empty:
        candidates["score"] = pd.Series(dtype=float)
        candidates["fallback_used"] = pd.Series(dtype=bool)
        return candidates

    # 4. 计算综合推荐得分
    w_sim = weights.get("cosine_similarity", 0.45)
    w_price = weights.get("price", 0.20)
    w_rating = weights.get("rating", 0.20)
    w_dist = weights.get("distance", 0.10)
    w_fac = weights.get("facilities", 0.05)

    candidates["score"] = (
        candidates["cosine_similarity"] * w_sim
        + (1.0 - candidates["price_normalized"]) * w_price
        + candidates["rating_normalized"] * w_rating
        + (1.0 - candidates["distance_normalized"]) * w_dist
        + candidates["facility_score"] * w_fac
    )
    candidates["fallback_used"] = fallback_used

    # 5. 稳定排序并返回 Top-K
    ranked = candidates.sort_values(
        by=["score", "cosine_similarity", "hotel_id"],
        ascending=[False, False, True],
        kind="mergesort",
    )
    return ranked.head(top_k).reset_index(drop=True)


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

    query_vector = np.array([[0.3, 0.4, 0.3]])
    query_conditions = {
        "price_range": (600, 1000),
        "min_rating": 4.2,
        "max_distance": 3.0,
        "facilities": {"pool": "是", "wifi": "是"},
    }
    priority_weights = {
        "cosine_similarity": 0.45,
        "price": 0.20,
        "rating": 0.20,
        "distance": 0.10,
        "facilities": 0.05,
    }

    results = recommend_hotels_by_metadata(
        hotels_df=hotels_df,
        query_vector=query_vector,
        conditions=query_conditions,
        weights=priority_weights,
        top_k=5,
    )

    output_cols = [
        "hotel_id",
        "description",
        "price",
        "rating",
        "distance",
        "facility_score",
        "cosine_similarity",
        "score",
        "fallback_used",
    ]
    print("推荐酒店结果:")
    print(results[output_cols].to_string(index=False))
