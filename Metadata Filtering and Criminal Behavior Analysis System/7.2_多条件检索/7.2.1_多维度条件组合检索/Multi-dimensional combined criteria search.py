from dataclasses import dataclass, field
from typing import List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class MultiConditionQuery:
    """多条件组合检索查询参数。"""
    query_vector: np.ndarray
    brands: Optional[List[str]] = None          # 品牌过滤（白名单）
    price_range: Optional[Tuple[float, float]] = None  # 价格区间 (min_price, max_price)
    min_rating: Optional[float] = None          # 最低评分阈值
    keywords: Optional[List[str]] = None        # 描述中需包含的关键词（任一命中）
    top_k: int = 5
    weights: Tuple[float, float, float] = (0.5, 0.2, 0.3)
    # 权重顺序：(语义相似度, 低价偏好分, 评分分)


def _safe_min_max_norm(series: pd.Series) -> pd.Series:
    """将数值列安全归一化到 [0, 1]；若无波动则返回 0.5。"""
    s = pd.to_numeric(series, errors="coerce").astype(float)
    s_min, s_max = s.min(), s.max()
    if pd.isna(s_min) or pd.isna(s_max) or np.isclose(s_max, s_min):
        return pd.Series(0.5, index=series.index, dtype=float)
    return (s - s_min) / (s_max - s_min)


def _apply_filters(df: pd.DataFrame, query: MultiConditionQuery) -> pd.DataFrame:
    """按多维业务条件执行过滤。"""
    mask = pd.Series(True, index=df.index)

    if query.brands:
        mask &= df["brand"].isin(query.brands)

    if query.price_range is not None:
        min_p, max_p = query.price_range
        if min_p > max_p:
            raise ValueError("price_range 的最低价不能高于最高价")
        prices = pd.to_numeric(df["price"], errors="coerce")
        mask &= (prices >= min_p) & (prices <= max_p)

    if query.min_rating is not None:
        ratings = pd.to_numeric(df["rating"], errors="coerce")
        mask &= ratings >= query.min_rating

    if query.keywords:
        kw_mask = pd.Series(False, index=df.index)
        desc_series = df["description"].astype(str)
        for kw in query.keywords:
            if kw.strip():
                kw_mask |= desc_series.str.contains(kw.strip(), case=False, na=False)
        mask &= kw_mask

    return df.loc[mask].copy()


def combined_search(
    items_df: pd.DataFrame,
    query: MultiConditionQuery,
) -> pd.DataFrame:
    """
    执行多条件组合检索：
    1. 条件过滤（品牌、价格区间、最低评分、关键词）
    2. 候选集语义相似度计算
    3. 候选集内多维指标归一化与加权排序
    """
    if items_df.empty:
        return items_df.copy()

    w_sim, w_price, w_rating = query.weights
    weight_sum = w_sim + w_price + w_rating
    if weight_sum <= 0:
        raise ValueError("权重之和必须大于 0")
    w_sim, w_price, w_rating = w_sim / weight_sum, w_price / weight_sum, w_rating / weight_sum

    # 1. 多条件过滤
    filtered_df = _apply_filters(items_df, query)
    if filtered_df.empty:
        empty_result = filtered_df.copy()
        empty_result["cosine_similarity"] = pd.Series(dtype=float)
        empty_result["score"] = pd.Series(dtype=float)
        return empty_result

    # 2. 向量维度校验与语义相似度计算
    q_vec = np.asarray(query.query_vector, dtype=np.float32)
    if q_vec.ndim == 1:
        q_vec = q_vec.reshape(1, -1)

    candidate_vectors = np.vstack(filtered_df["vector"].to_numpy()).astype(np.float32)
    if q_vec.shape[1] != candidate_vectors.shape[1]:
        raise ValueError("query_vector 与候选商品向量的维度不一致")

    similarities = cosine_similarity(q_vec, candidate_vectors)[0]
    filtered_df["cosine_similarity"] = np.clip(similarities, 0.0, 1.0)

    # 3. 候选集内指标归一化（价格越低得分越高，评分越高得分越高）
    price_norm = _safe_min_max_norm(filtered_df["price"])
    rating_norm = _safe_min_max_norm(filtered_df["rating"])
    low_price_score = 1.0 - price_norm

    filtered_df["score"] = (
        filtered_df["cosine_similarity"] * w_sim
        + low_price_score * w_price
        + rating_norm * w_rating
    )

    # 4. 稳定排序并返回 Top-K
    ranked_df = filtered_df.sort_values(
        by=["score", "cosine_similarity", "item_id"],
        ascending=[False, False, True],
        kind="mergesort",
    )
    return ranked_df.head(query.top_k).reset_index(drop=True)


if __name__ == "__main__":
    data = {
        "item_id": [1, 2, 3, 4, 5],
        "description": ["降噪耳机", "运动手表", "长续航耳机", "健康监测手表", "高保真音响"],
        "vector": [
            [0.1, 0.2, 0.3],
            [0.4, 0.5, 0.6],
            [0.2, 0.1, 0.4],
            [0.5, 0.4, 0.3],
            [0.3, 0.6, 0.1],
        ],
        "price": [800, 1200, 900, 1100, 2000],
        "brand": ["BrandA", "BrandB", "BrandA", "BrandC", "BrandD"],
        "rating": [4.3, 4.7, 4.0, 4.8, 4.2],
    }
    items_df = pd.DataFrame(data)

    query = MultiConditionQuery(
        query_vector=np.array([[0.3, 0.4, 0.3]]),
        brands=["BrandA", "BrandB", "BrandC"],
        price_range=(700, 1500),
        min_rating=4.2,
        keywords=["耳机", "手表"],
        top_k=5,
        weights=(0.5, 0.2, 0.3),
    )

    results = combined_search(items_df, query)
    output_cols = ["item_id", "description", "price", "brand", "rating", "cosine_similarity", "score"]
    print("多条件组合检索结果:")
    print(results[output_cols].to_string(index=False))
