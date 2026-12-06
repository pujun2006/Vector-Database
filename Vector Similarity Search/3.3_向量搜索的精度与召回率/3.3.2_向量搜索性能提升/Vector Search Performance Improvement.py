import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np


def generate_clustered_vectors(
    num_vectors: int = 20000,
    num_queries: int = 200,
    dimensions: int = 128,
    num_clusters: int = 32,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """
    生成带聚类结构的向量库与查询向量（更贴近真实语义向量分布）。
    """
    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((num_clusters, dimensions), dtype=np.float32) * 3.0

    # 为数据库向量分配聚类中心并叠加局部噪声
    db_cluster_ids = rng.integers(0, num_clusters, size=num_vectors)
    database = centers[db_cluster_ids] + rng.standard_normal(
        (num_vectors, dimensions), dtype=np.float32
    ) * 0.6

    # 查询向量从部分簇附近采样，模拟真实检索请求
    q_cluster_ids = rng.integers(0, num_clusters, size=num_queries)
    queries = centers[q_cluster_ids] + rng.standard_normal(
        (num_queries, dimensions), dtype=np.float32
    ) * 0.6

    return database, queries


def exact_topk_brute_force(
    queries: np.ndarray,
    database: np.ndarray,
    top_k: int = 10,
) -> list[list[int]]:
    """
    精确暴力 Top-K 检索（作为耗时与 Recall@K 基准）。
    使用 squared Euclidean 距离等价排序，避免不必要的开方运算。
    """
    # ||q - x||^2 = ||q||^2 + ||x||^2 - 2 * q . x
    q_sq = np.sum(queries * queries, axis=1, keepdims=True)          # (Q, 1)
    db_sq = np.sum(database * database, axis=1, keepdims=True).T     # (1, N)
    dist_sq = np.maximum(q_sq + db_sq - 2.0 * (queries @ database.T), 0.0)

    k_eff = min(top_k, database.shape[0])
    part_idx = np.argpartition(dist_sq, kth=k_eff - 1, axis=1)[:, :k_eff]
    part_vals = np.take_along_axis(dist_sq, part_idx, axis=1)
    order = np.argsort(part_vals, axis=1)
    top_indices = np.take_along_axis(part_idx, order, axis=1)
    return [row.tolist() for row in top_indices]


def parallel_block_topk(
    queries: np.ndarray,
    database: np.ndarray,
    top_k: int = 10,
    block_size: int = 2000,
    max_workers: int = 4,
) -> list[list[int]]:
    """
    分块 + 线程池暴力 Top-K（处理尾部余数块，用于对比多线程调度开销）。
    """
    n_db = database.shape[0]
    k_eff = min(top_k, n_db)
    blocks = [
        (start, database[start : min(start + block_size, n_db)])
        for start in range(0, n_db, block_size)
    ]

    def search_block(args: tuple[int, np.ndarray]):
        start_idx, block = args
        q_sq = np.sum(queries * queries, axis=1, keepdims=True)
        b_sq = np.sum(block * block, axis=1, keepdims=True).T
        dist_sq = np.maximum(q_sq + b_sq - 2.0 * (queries @ block.T), 0.0)

        bk = min(k_eff, block.shape[0])
        p_idx = np.argpartition(dist_sq, kth=bk - 1, axis=1)[:, :bk]
        p_val = np.take_along_axis(dist_sq, p_idx, axis=1)
        return start_idx, p_idx + start_idx, p_val

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        block_outputs = list(executor.map(search_block, blocks))

    results: list[list[int]] = []
    n_q = queries.shape[0]
    for qi in range(n_q):
        cand_indices = []
        cand_dists = []
        for _, b_idx, b_val in block_outputs:
            cand_indices.append(b_idx[qi])
            cand_dists.append(b_val[qi])
        all_idx = np.concatenate(cand_indices)
        all_val = np.concatenate(cand_dists)
        order = np.argsort(all_val)[:k_eff]
        results.append(all_idx[order].tolist())

    return results


class SimpleIVFQuantizedIndex:
    """
    简化版 IVF（聚类倒排剪枝）+ INT8 标量量化 + 原始向量重排索引：
    1. 训练阶段：用 k-means 划分 nlist 个簇，建立倒排桶；同时对向量做 INT8 量化降内存。
    2. 检索阶段：先找最近的 nprobe 个簇中心，仅在对应桶内用 INT8 近似距离初筛候选，
       最后用原始 float32 向量对候选集精排返回 Top-K。
    """

    def __init__(self, nlist: int = 32, n_iters: int = 12, seed: int = 42):
        self.nlist = nlist
        self.n_iters = n_iters
        self.seed = seed
        self.centroids: np.ndarray | None = None
        self.inverted_lists: list[np.ndarray] = []
        self.db_original: np.ndarray | None = None
        self.db_int8: np.ndarray | None = None
        self.scale: float = 1.0
        self.min_val: float = 0.0

    def fit(self, database: np.ndarray) -> None:
        rng = np.random.default_rng(self.seed)
        n_db, _ = database.shape
        self.db_original = database

        # 1. 轻量 k-means 划分聚类中心
        init_ids = rng.choice(n_db, size=min(self.nlist, n_db), replace=False)
        centroids = database[init_ids].copy()

        for _ in range(self.n_iters):
            # 计算各向量到各质心的平方距离
            d_sq = (
                np.sum(database * database, axis=1, keepdims=True)
                + np.sum(centroids * centroids, axis=1, keepdims=True).T
                - 2.0 * (database @ centroids.T)
            )
            assign = np.argmin(d_sq, axis=1)
            for c in range(self.nlist):
                members = database[assign == c]
                if len(members) > 0:
                    centroids[c] = members.mean(axis=0)
                else:
                    centroids[c] = database[rng.integers(0, n_db)]

        self.centroids = centroids
        d_sq_final = (
            np.sum(database * database, axis=1, keepdims=True)
            + np.sum(centroids * centroids, axis=1, keepdims=True).T
            - 2.0 * (database @ centroids.T)
        )
        final_assign = np.argmin(d_sq_final, axis=1)
        self.inverted_lists = [
            np.flatnonzero(final_assign == c).astype(np.int64) for c in range(self.nlist)
        ]

        # 2. INT8 标量量化（将 float32 映射到 [0, 255] uint8，内存降至约 1/4）
        self.min_val = float(database.min())
        max_val = float(database.max())
        span = max(max_val - self.min_val, 1e-8)
        self.scale = span / 255.0
        quantized = np.clip(np.round((database - self.min_val) / self.scale), 0, 255)
        self.db_int8 = quantized.astype(np.uint8)

    def search(
        self,
        queries: np.ndarray,
        top_k: int = 10,
        nprobe: int = 4,
        rerank_factor: int = 3,
    ) -> list[list[int]]:
        assert self.centroids is not None and self.db_int8 is not None and self.db_original is not None

        n_probe_eff = min(nprobe, self.nlist)
        # 找最近的 nprobe 个聚类中心
        q_c_dist = (
            np.sum(queries * queries, axis=1, keepdims=True)
            + np.sum(self.centroids * self.centroids, axis=1, keepdims=True).T
            - 2.0 * (queries @ self.centroids.T)
        )
        probe_clusters = np.argsort(q_c_dist, axis=1)[:, :n_probe_eff]

        # 将查询向量量化到同一标尺，加速桶内近似算分
        q_quant = np.clip(
            np.round((queries - self.min_val) / self.scale), 0, 255
        ).astype(np.int32)

        results: list[list[int]] = []
        cand_budget = max(top_k * rerank_factor, top_k)

        for qi in range(queries.shape[0]):
            buckets = [self.inverted_lists[c] for c in probe_clusters[qi] if len(self.inverted_lists[c]) > 0]
            if not buckets:
                results.append([])
                continue

            cand_ids = np.unique(np.concatenate(buckets))
            # INT8 近似距离粗筛
            diff_q = self.db_int8[cand_ids].astype(np.int32) - q_quant[qi]
            approx_dist = np.sum(diff_q * diff_q, axis=1)

            k_pre = min(cand_budget, len(cand_ids))
            pre_idx = np.argpartition(approx_dist, kth=k_pre - 1)[:k_pre]
            rerank_ids = cand_ids[pre_idx]

            # 原始 float32 向量精确重排
            diff_exact = self.db_original[rerank_ids] - queries[qi]
            exact_dist = np.sum(diff_exact * diff_exact, axis=1)
            final_order = np.argsort(exact_dist)[: min(top_k, len(rerank_ids))]
            results.append(rerank_ids[final_order].tolist())

        return results


def recall_at_k(pred_lists: list[list[int]], gt_lists: list[list[int]], k: int) -> float:
    recalls = []
    for pred, gt in zip(pred_lists, gt_lists):
        gt_set = set(gt[:k])
        if not gt_set:
            continue
        pred_set = set(pred[:k])
        recalls.append(len(pred_set & gt_set) / len(gt_set))
    return float(np.mean(recalls)) if recalls else 0.0


def benchmark_method(name: str, fn, gt_topk: list[list[int]], k: int, num_queries: int) -> None:
    # 预热一次，减少冷启动误差
    _ = fn()
    t0 = time.perf_counter()
    preds = fn()
    elapsed = time.perf_counter() - t0
    rec = recall_at_k(preds, gt_topk, k)
    qps = num_queries / max(elapsed, 1e-12)
    print(f"{name:<34} | 耗时: {elapsed*1000:7.2f} ms | QPS: {qps:8.1f} | Recall@{k}: {rec:.4f}")


if __name__ == "__main__":
    num_vectors = 20000
    num_queries = 200
    dimensions = 128
    top_k = 10

    db, qs = generate_clustered_vectors(
        num_vectors=num_vectors,
        num_queries=num_queries,
        dimensions=dimensions,
        num_clusters=32,
        seed=42,
    )

    gt = exact_topk_brute_force(qs, db, top_k=top_k)

    index = SimpleIVFQuantizedIndex(nlist=32, n_iters=10, seed=42)
    index.fit(db)

    print(f"数据规模: {num_vectors} 条 x {dimensions} 维 | 查询数: {num_queries} | Top-{top_k}\n")
    benchmark_method(
        "1. 精确暴力检索 (Baseline)",
        lambda: exact_topk_brute_force(qs, db, top_k=top_k),
        gt,
        top_k,
        num_queries,
    )
    benchmark_method(
        "2. 分块+多线程暴力检索 (无剪枝)",
        lambda: parallel_block_topk(qs, db, top_k=top_k, block_size=2500, max_workers=4),
        gt,
        top_k,
        num_queries,
    )
    benchmark_method(
        "3. IVF(nprobe=2) + INT8 + 精排",
        lambda: index.search(qs, top_k=top_k, nprobe=2, rerank_factor=3),
        gt,
        top_k,
        num_queries,
    )
    benchmark_method(
        "4. IVF(nprobe=8) + INT8 + 精排",
        lambda: index.search(qs, top_k=top_k, nprobe=8, rerank_factor=3),
        gt,
        top_k,
        num_queries,
    )
