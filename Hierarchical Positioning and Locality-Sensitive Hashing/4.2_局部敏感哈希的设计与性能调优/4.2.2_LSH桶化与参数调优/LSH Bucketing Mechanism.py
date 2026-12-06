import time
import numpy as np


def generate_vectors(
    num_vectors: int = 2000,
    dimensions: int = 32,
    seed: int = 42,
) -> np.ndarray:
    """生成零均值高维向量，更贴近余弦相似度检索场景。"""
    rng = np.random.default_rng(seed)
    return rng.standard_normal((num_vectors, dimensions))


def cosine_similarities(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """计算查询向量与向量矩阵的余弦相似度。"""
    q_norm = np.linalg.norm(query)
    m_norms = np.linalg.norm(matrix, axis=1)
    denom = np.maximum(q_norm * m_norms, 1e-12)
    return (matrix @ query) / denom


class TunableCosineLSH:
    """支持桶化统计、精排与召回评估的多表余弦 LSH。"""

    def __init__(
        self,
        dimensions: int,
        num_hashes: int = 8,
        num_tables: int = 6,
        seed: int = 42,
    ) -> None:
        if not (1 <= num_hashes <= 62):
            raise ValueError("num_hashes 必须在 1 到 62 之间")
        if num_tables <= 0:
            raise ValueError("num_tables 必须为正整数")

        self.dimensions = dimensions
        self.num_hashes = num_hashes
        self.num_tables = num_tables
        rng = np.random.default_rng(seed)

        # (L, K, D)
        self.hash_planes = rng.standard_normal((num_tables, num_hashes, dimensions))
        self.bit_weights = 1 << np.arange(num_hashes, dtype=np.int64)
        self.tables: list[dict[int, list[int]]] = [{} for _ in range(num_tables)]
        self.vectors: np.ndarray | None = None

    def _hash_batch(self, vectors: np.ndarray, table_id: int) -> np.ndarray:
        """批量生成整张表所有向量的整数桶键，形状 (N,)。"""
        planes = self.hash_planes[table_id]  # (K, D)
        projections = vectors @ planes.T      # (N, K)
        bits = (projections > 0.0).astype(np.int64)
        return bits @ self.bit_weights

    def _hash_single(self, vector: np.ndarray, table_id: int) -> int:
        """生成单个查询向量在指定表中的整数桶键。"""
        planes = self.hash_planes[table_id]  # (K, D)
        projections = planes @ vector         # (K,)
        bits = (projections > 0.0).astype(np.int64)
        return int(bits @ self.bit_weights)

    def insert(self, vectors: np.ndarray) -> None:
        """将向量批量分桶插入所有哈希表。"""
        arr = np.asarray(vectors, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != self.dimensions:
            raise ValueError(f"期望向量形状为 (N, {self.dimensions})，实际为 {arr.shape}")

        self.vectors = arr
        self.tables = [{} for _ in range(self.num_tables)]

        for t in range(self.num_tables):
            bucket_ids = self._hash_batch(arr, t).tolist()
            table = self.tables[t]
            for idx, b_id in enumerate(bucket_ids):
                table.setdefault(b_id, []).append(idx)

    def query_candidates(self, query_vector: np.ndarray) -> list[int]:
        """合并多表命中桶中的去重候选索引。"""
        q = np.asarray(query_vector, dtype=np.float64)
        candidates: set[int] = set()
        for t in range(self.num_tables):
            b_id = self._hash_single(q, t)
            candidates.update(self.tables[t].get(b_id, ()))
        return sorted(candidates)

    def query_top_k(
        self,
        query_vector: np.ndarray,
        top_k: int = 10,
        fallback_if_empty: bool = True,
    ) -> tuple[list[tuple[int, float]], int]:
        """返回 ([(索引, 余弦相似度), ...], 候选集大小)。"""
        if self.vectors is None:
            raise RuntimeError("请先调用 insert() 构建哈希桶")

        q = np.asarray(query_vector, dtype=np.float64)
        cand_indices = self.query_candidates(q)

        if not cand_indices and fallback_if_empty:
            cand_arr = np.arange(len(self.vectors), dtype=np.int64)
        elif not cand_indices:
            return [], 0
        else:
            cand_arr = np.asarray(cand_indices, dtype=np.int64)

        cand_vecs = self.vectors[cand_arr]
        sims = cosine_similarities(q, cand_vecs)
        order = np.argsort(-sims)[:top_k]

        ranked = [(int(cand_arr[i]), float(sims[i])) for i in order]
        return ranked, len(cand_arr)

    def bucket_stats(self) -> list[dict[str, float | int]]:
        """统计各哈希表的桶数量与桶内元素分布。"""
        stats: list[dict[str, float | int]] = []
        for t, table in enumerate(self.tables):
            sizes = np.array([len(v) for v in table.values()], dtype=np.float64)
            if sizes.size == 0:
                stats.append({
                    "table_id": t,
                    "num_buckets": 0,
                    "max_bucket_size": 0,
                    "mean_bucket_size": 0.0,
                    "p95_bucket_size": 0.0,
                })
            else:
                stats.append({
                    "table_id": t,
                    "num_buckets": int(sizes.size),
                    "max_bucket_size": int(sizes.max()),
                    "mean_bucket_size": round(float(sizes.mean()), 2),
                    "p95_bucket_size": round(float(np.percentile(sizes, 95)), 2),
                })
        return stats


def evaluate_tuning(
    vectors: np.ndarray,
    queries: np.ndarray,
    param_grid: list[tuple[int, int]],
    top_k: int = 10,
    seed: int = 42,
) -> None:
    """对比不同 (num_hashes, num_tables) 下的召回率、候选集占比与查询耗时。"""
    n_total, dim = vectors.shape
    exact_top_k_sets: list[set[int]] = []
    for q in queries:
        sims = cosine_similarities(q, vectors)
        exact_top_k_sets.append(set(np.argsort(-sims)[:top_k].tolist()))

    print(f"{'K(hashes)':>9} | {'L(tables)':>9} | {'Recall@K':>8} | {'CandRatio':>9} | {'Query(ms)':>9}")
    print("-" * 56)

    for k, l in param_grid:
        lsh = TunableCosineLSH(dimensions=dim, num_hashes=k, num_tables=l, seed=seed)
        lsh.insert(vectors)

        recalls: list[float] = []
        cand_ratios: list[float] = []
        t0 = time.perf_counter()

        for idx_q, q in enumerate(queries):
            ranked, cand_cnt = lsh.query_top_k(q, top_k=top_k, fallback_if_empty=False)
            pred_set = {item[0] for item in ranked}
            hit = len(pred_set & exact_top_k_sets[idx_q])
            recalls.append(hit / top_k)
            cand_ratios.append(cand_cnt / n_total)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / len(queries)
        print(
            f"{k:9d} | {l:9d} | {np.mean(recalls):8.3f} | "
            f"{np.mean(cand_ratios):9.3f} | {elapsed_ms:9.3f}"
        )


if __name__ == "__main__":
    data_vectors = generate_vectors(num_vectors=2000, dimensions=32, seed=42)
    lsh = TunableCosineLSH(dimensions=32, num_hashes=6, num_tables=5, seed=42)
    lsh.insert(data_vectors)

    print("桶化分布统计:")
    for row in lsh.bucket_stats():
        print(" ", row)

    rng = np.random.default_rng(123)
    test_queries = data_vectors[:30] + 0.15 * rng.standard_normal((30, 32))

    print("\n单条查询示例:")
    single_res, cand_n = lsh.query_top_k(test_queries[0], top_k=5)
    print(f"候选集大小: {cand_n}/{len(data_vectors)}，Top-5 (索引, 相似度): {[(i, round(s, 4)) for i, s in single_res]}")

    print("\n多组 (K, L) 参数调优对比:")
    grid = [(4, 3), (6, 5), (8, 8), (10, 12)]
    evaluate_tuning(data_vectors, test_queries, grid, top_k=10, seed=42)
