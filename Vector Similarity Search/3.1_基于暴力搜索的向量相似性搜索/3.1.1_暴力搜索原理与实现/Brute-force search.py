import numpy as np
from scipy.spatial.distance import cdist


def generate_vector_database(
    num_vectors: int = 1000,
    dimensions: int = 50,
    seed: int = 42,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.random((num_vectors, dimensions), dtype=np.float32)


def brute_force_search(
    query: np.ndarray,
    database: np.ndarray,
    top_k: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    q = np.asarray(query, dtype=np.float32)
    db = np.asarray(database, dtype=np.float32)

    if q.ndim == 1:
        q = q[None, :]
    if q.shape[0] != 1:
        raise ValueError(f"Expected single query of shape (1, d), got {q.shape}")
    if db.shape[0] == 0:
        raise ValueError("Database is empty")

    k = min(top_k, db.shape[0])
    distances = cdist(q, db, metric="euclidean").reshape(-1)

    # 先用 argpartition 选出最小的 k 个候选，再按距离升序排列
    candidate_idx = np.argpartition(distances, kth=k - 1)[:k]
    order = np.argsort(distances[candidate_idx])
    top_k_indices = candidate_idx[order]
    top_k_distances = distances[top_k_indices]

    return top_k_indices, top_k_distances


if __name__ == "__main__":
    rng = np.random.default_rng(123)
    vector_database = generate_vector_database(num_vectors=1000, dimensions=50, seed=42)
    query_vector = rng.random((1, 50), dtype=np.float32)

    top_k = 5
    nearest_indices, nearest_distances = brute_force_search(
        query_vector, vector_database, top_k=top_k
    )

    print(f"查询向量前 5 维: {query_vector.ravel()[:5]}")
    print(f"最近的 {top_k} 个向量索引: {nearest_indices}")
    print(f"对应的欧氏距离: {nearest_distances}")
