from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import pandas as pd


def search_items_with_metadata(
    item_vectors: np.ndarray,
    item_metadata: pd.DataFrame,
    query_vector: np.ndarray,
    selected_category: str,
    max_price: float,
    top_k: int = 10,
) -> pd.DataFrame:
    """
    基于元数据预过滤 + 余弦相似度的商品检索函数。
    """
    # 1. 基础输入校验
    if item_vectors.ndim != 2 or len(item_vectors) != len(item_metadata):
        raise ValueError("item_vectors 必须是二维数组，且行数必须与 item_metadata 一致")

    query_2d = np.asarray(query_vector, dtype=np.float64)
    if query_2d.ndim == 1:
        query_2d = query_2d.reshape(1, -1)
    if query_2d.shape[1] != item_vectors.shape[1]:
        raise ValueError("query_vector 与 item_vectors 的向量维度不匹配")

    # 2. 元数据预过滤，获取符合条件的相对位置索引（0..N-1）
    mask = (
        (item_metadata["category"] == selected_category)
        & (item_metadata["price"] <= max_price)
    ).to_numpy()

    candidate_pos = np.flatnonzero(mask)
    if candidate_pos.size == 0:
        empty_df = item_metadata.iloc[0:0].copy()
        empty_df["cosine_similarity"] = pd.Series(dtype=np.float64)
        return empty_df

    # 3. 仅对候选子集向量计算余弦相似度
    candidate_vectors = item_vectors[candidate_pos]
    similarities = cosine_similarity(query_2d, candidate_vectors)[0]

    # 4. 组装结果并排序（相似度降序；若并列，按 item_id 升序保证稳定）
    results = item_metadata.iloc[candidate_pos].copy()
    results["cosine_similarity"] = similarities
    results = results.sort_values(
        by=["cosine_similarity", "item_id"],
        ascending=[False, True],
        kind="mergesort",
    )

    return results.head(top_k).reset_index(drop=True)


if __name__ == "__main__":
    item_vectors = np.array([
        [0.1, 0.2, 0.3],  # item_id=1
        [0.3, 0.2, 0.1],  # item_id=2
        [0.2, 0.1, 0.4],  # item_id=3
        [0.4, 0.3, 0.2],  # item_id=4
    ], dtype=np.float64)

    item_metadata = pd.DataFrame({
        "item_id": [1, 2, 3, 4],
        "category": ["electronics", "fashion", "electronics", "fashion"],
        "price": [500, 150, 700, 100],
    })

    query_vector = np.array([0.2, 0.2, 0.2], dtype=np.float64)

    final_results = search_items_with_metadata(
        item_vectors=item_vectors,
        item_metadata=item_metadata,
        query_vector=query_vector,
        selected_category="electronics",
        max_price=600,
        top_k=5,
    )

    print("检索结果:")
    print(final_results)
