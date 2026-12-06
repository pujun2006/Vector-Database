import numpy as np


def generate_vectors(
    num_vectors: int = 1000,
    dimensions: int = 64,
    seed: int = 42,
) -> np.ndarray:
    """生成随机向量数据（默认零均值分布，避免全部挤在单一正象限）。"""
    rng = np.random.default_rng(seed)
    return rng.standard_normal((num_vectors, dimensions))


def cosine_similarity_batch(query: np.ndarray, candidates: np.ndarray) -> np.ndarray:
    """计算查询向量与候选向量矩阵之间的余弦相似度。"""
    q_norm = np.linalg.norm(query)
    c_norms = np.linalg.norm(candidates, axis=1)
    denom = np.maximum(q_norm * c_norms, 1e-12)
    return (candidates @ query) / denom


class MultiTableCosineLSH:
    """基于随机超平面与多哈希表的余弦相似度近似最近邻检索（LSH）。"""

    def __init__(
        self,
        dimensions: int,
        num_hashes: int = 8,
        num_tables: int = 6,
        seed: int = 42,
    ) -> None:
        if num_hashes <= 0 or num_hashes > 62:
            raise ValueError("num_hashes 必须在 1 到 62 之间，以保证整数位掩码安全")
        if num_tables <= 0:
            raise ValueError("num_tables 必须为正整数")

        self.dimensions = dimensions
        self.num_hashes = num_hashes
        self.num_tables = num_tables
        rng = np.random.default_rng(seed)

        # 形状: (num_tables, num_hashes, dimensions)
        self.tables_planes = rng.standard_normal((num_tables, num_hashes, dimensions))
        self.bit_weights = (1 << np.arange(num_hashes, dtype=np.int64))
        self.hash_tables: list[dict[int, list[int]]] = [
            {} for _ in range(num_tables)
        ]
        self.data_vectors: np.ndarray | None = None

    def _batch_hash_table(self, vectors: np.ndarray, table_idx: int) -> np.ndarray:
        """批量计算单个哈希表中所有向量的整数桶键，返回形状 (N,)。"""
        planes = self.tables_planes[table_idx]  # (K, D)
        projections = vectors @ planes.T        # (N, K)
        bits = (projections > 0.0).astype(np.int64)
        return bits @ self.bit_weights        # (N,)

    def _single_hash_table(self, vector: np.ndarray, table_idx: int) -> int:
        """计算单个查询向量在指定哈希表中的整数桶键。"""
        planes = self.tables_planes[table_idx]  # (K, D)
        projections = planes @ vector           # (K,)
        bits = (projections > 0.0).astype(np.int64)
        return int(bits @ self.bit_weights)

    def fit(self, vectors: np.ndarray) -> None:
        """构建 L 个哈希桶索引。"""
        vectors = np.asarray(vectors, dtype=np.float64)
        if vectors.ndim != 2 or vectors.shape[1] != self.dimensions:
            raise ValueError(f"输入向量形状应为 (N, {self.dimensions})，实际为 {vectors.shape}")

        self.data_vectors = vectors
        self.hash_tables = [{} for _ in range(self.num_tables)]

        for t in range(self.num_tables):
            buckets = self._batch_hash_table(vectors, t)
            table = self.hash_tables[t]
            for idx, bucket_id in enumerate(buckets.tolist()):
                table.setdefault(bucket_id, []).append(idx)

    def query(
        self,
        query_vector: np.ndarray,
        top_k: int = 5,
        fallback_all_if_empty: bool = True,
    ) -> list[tuple[int, float]]:
        """
        检索与 query_vector 最相似的 top_k 向量。
        返回 [(原始索引, 余弦相似度), ...]，按相似度降序排列。
        """
        if self.data_vectors is None:
            raise RuntimeError("请先调用 fit() 构建哈希索引")

        q = np.asarray(query_vector, dtype=np.float64)
        if q.shape != (self.dimensions,):
            raise ValueError(f"查询向量形状应为 ({self.dimensions},)，实际为 {q.shape}")

        candidate_set: set[int] = set()
        for t in range(self.num_tables):
            bucket_id = self._single_hash_table(q, t)
            candidate_set.update(self.hash_tables[t].get(bucket_id, ()))

        if not candidate_set and fallback_all_if_empty:
            candidate_indices = np.arange(len(self.data_vectors), dtype=np.int64)
        elif not candidate_set:
            return []
        else:
            candidate_indices = np.fromiter(candidate_set, dtype=np.int64)

        candidate_vecs = self.data_vectors[candidate_indices]
        scores = cosine_similarity_batch(q, candidate_vecs)
        order = np.argsort(-scores)[:top_k]

        return [
            (int(candidate_indices[i]), float(scores[i]))
            for i in order
        ]


if __name__ == "__main__":
    vectors = generate_vectors(num_vectors=2000, dimensions=64, seed=42)
    lsh = MultiTableCosineLSH(dimensions=64, num_hashes=8, num_tables=8, seed=42)
    lsh.fit(vectors)

    query_vec = vectors[0] + 0.05 * np.random.default_rng(7).standard_normal(64)
    results = lsh.query(query_vec, top_k=5)

    # 对比精确全量检索结果
    exact_scores = cosine_similarity_batch(query_vec, vectors)
    exact_top5 = np.argsort(-exact_scores)[:5]

    print("LSH Top-5 (索引, 余弦相似度):", [(idx, round(sim, 4)) for idx, sim in results])
    print("精确 Top-5 (索引, 余弦相似度):", [(int(i), round(float(exact_scores[i]), 4)) for i in exact_top5])
