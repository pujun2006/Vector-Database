import sys
import time
import numpy as np


def generate_vectors(
    num_vectors: int = 5000,
    dimensions: int = 64,
    seed: int = 42,
) -> np.ndarray:
    """生成零均值向量矩阵，避免全部集中在单一正象限。"""
    rng = np.random.default_rng(seed)
    return rng.standard_normal((num_vectors, dimensions))


def cosine_similarities(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """计算查询向量与候选向量矩阵的余弦相似度。"""
    q_norm = np.linalg.norm(query)
    m_norms = np.linalg.norm(matrix, axis=1)
    denom = np.maximum(q_norm * m_norms, 1e-12)
    return (matrix @ query) / denom


class BenchmarkedCosineLSH:
    """支持内存明细统计、精排与召回/延迟评测的多表余弦 LSH。"""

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
        """批量计算单张表中所有向量的整型桶键。"""
        planes = self.hash_planes[table_id]  # (K, D)
        projections = vectors @ planes.T      # (N, K)
        bits = (projections > 0.0).astype(np.int64)
        return bits @ self.bit_weights

    def _hash_single(self, vector: np.ndarray, table_id: int) -> int:
        """计算单个查询向量在指定表中的整型桶键。"""
        planes = self.hash_planes[table_id]  # (K, D)
        projections = planes @ vector         # (K,)
        bits = (projections > 0.0).astype(np.int64)
        return int(bits @ self.bit_weights)

    def insert(self, vectors: np.ndarray) -> None:
        """构建 L 个哈希桶索引。"""
        arr = np.asarray(vectors, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != self.dimensions:
            raise ValueError(f"输入形状应为 (N, {self.dimensions})，实际为 {arr.shape}")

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
        return list(candidates)

    def query_top_k(
        self,
        query_vector: np.ndarray,
        top_k: int = 10,
        fallback_if_empty: bool = True,
    ) -> tuple[list[tuple[int, float]], int]:
        """返回 ([(索引, 余弦相似度), ...], 候选集大小)。"""
        if self.vectors is None:
            raise RuntimeError("请先调用 insert() 构建索引")

        q = np.asarray(query_vector, dtype=np.float64)
        cand_list = self.query_candidates(q)

        if not cand_list and fallback_if_empty:
            cand_arr = np.arange(len(self.vectors), dtype=np.int64)
        elif not cand_list:
            return [], 0
        else:
            cand_arr = np.asarray(cand_list, dtype=np.int64)

        cand_vecs = self.vectors[cand_arr]
        sims = cosine_similarities(q, cand_vecs)
        order = np.argsort(-sims)[:top_k]

        ranked = [(int(cand_arr[i]), float(sims[i])) for i in order]
        return ranked, len(cand_arr)

    def estimate_memory_breakdown(self, include_raw_vectors: bool = True) -> dict[str, int]:
        """
        估算 LSH 关键内存组成部分（单位：字节）：
        - planes_bytes: 超平面参数矩阵占用
        - buckets_bytes: 字典表头、桶键与索引列表指针数组占用
        - raw_vectors_bytes: 精排所需原始向量矩阵占用（可选）
        """
        planes_bytes = int(self.hash_planes.nbytes + self.bit_weights.nbytes)

        ptr_size = sys.getsizeof(0)  # 单个列表槽位指针大小
        buckets_bytes = int(sys.getsizeof(self.tables))
        for table in self.tables:
            buckets_bytes += int(sys.getsizeof(table))
            for bucket_key, indices in table.items():
                buckets_bytes += int(sys.getsizeof(bucket_key))
                buckets_bytes += int(sys.getsizeof(indices)) + len(indices) * ptr_size

        raw_vectors_bytes = (
            int(self.vectors.nbytes)
            if (include_raw_vectors and self.vectors is not None)
            else 0
        )
        total_bytes = planes_bytes + buckets_bytes + raw_vectors_bytes

        return {
            "planes_bytes": planes_bytes,
            "buckets_bytes": buckets_bytes,
            "raw_vectors_bytes": raw_vectors_bytes,
            "total_bytes": total_bytes,
        }


def run_benchmark(
    num_vectors: int = 5000,
    dimensions: int = 64,
    num_queries: int = 100,
    top_k: int = 10,
    configs: list[tuple[int, int]] | None = None,
    seed: int = 42,
) -> None:
    """运行多组 (K, L) 参数基准测试，并与全量精确检索对比。"""
    if configs is None:
        configs = [(6, 4), (8, 6), (10, 10)]

    vectors = generate_vectors(num_vectors=num_vectors, dimensions=dimensions, seed=seed)
    rng = np.random.default_rng(seed + 1)
    # 构造含近邻扰动的查询向量集
    base_idx = rng.integers(0, num_vectors, size=num_queries)
    queries = vectors[base_idx] + 0.1 * rng.standard_normal((num_queries, dimensions))

    # 全量精确检索基线
    exact_top_k_sets: list[set[int]] = []
    t_exact_start = time.perf_counter()
    for q in queries:
        sims = cosine_similarities(q, vectors)
        exact_top_k_sets.append(set(np.argsort(-sims)[:top_k].tolist()))
    exact_avg_ms = (time.perf_counter() - t_exact_start) * 1000.0 / num_queries

    print(
        f"数据集: N={num_vectors}, D={dimensions}, 查询数={num_queries}, "
        f"全量检索平均耗时={exact_avg_ms:.3f} ms/query\n"
    )
    print(
        f"{'K':>3} | {'L':>3} | {'Build(ms)':>9} | {'Query(ms)':>9} | "
        f"{'Recall@K':>8} | {'CandRatio':>9} | {'IdxMem(KB)':>10}"
    )
    print("-" * 74)

    for k, l in configs:
        lsh = BenchmarkedCosineLSH(dimensions=dimensions, num_hashes=k, num_tables=l, seed=seed)

        t_build_start = time.perf_counter()
        lsh.insert(vectors)
        build_ms = (time.perf_counter() - t_build_start) * 1000.0

        recalls: list[float] = []
        cand_ratios: list[float] = []

        t_q_start = time.perf_counter()
        for idx_q, q in enumerate(queries):
            ranked, cand_cnt = lsh.query_top_k(q, top_k=top_k, fallback_if_empty=False)
            pred_set = {item[0] for item in ranked}
            recalls.append(len(pred_set & exact_top_k_sets[idx_q]) / top_k)
            cand_ratios.append(cand_cnt / num_vectors)
        query_avg_ms = (time.perf_counter() - t_q_start) * 1000.0 / num_queries

        mem = lsh.estimate_memory_breakdown(include_raw_vectors=False)
        idx_mem_kb = (mem["planes_bytes"] + mem["buckets_bytes"]) / 1024.0

        print(
            f"{k:3d} | {l:3d} | {build_ms:9.2f} | {query_avg_ms:9.3f} | "
            f"{np.mean(recalls):8.3f} | {np.mean(cand_ratios):9.3f} | {idx_mem_kb:10.1f}"
        )


if __name__ == "__main__":
    run_benchmark()
