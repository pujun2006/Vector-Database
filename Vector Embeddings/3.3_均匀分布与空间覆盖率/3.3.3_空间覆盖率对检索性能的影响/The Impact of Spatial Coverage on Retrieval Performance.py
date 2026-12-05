import time
import numpy as np
from scipy.spatial.distance import cdist


def generate_vectors(num_points: int = 2000, dimensions: int = 50, seed: int = 42) -> np.ndarray:
    """生成高维向量数据（避免在函数内部反复重置全局种子导致复用异常）"""
    rng = np.random.default_rng(seed)
    return rng.random((num_points, dimensions), dtype=np.float32)


def compute_pairwise_coverage(data: np.ndarray, threshold: float) -> float:
    """
    计算数据集中“非自身点对”距离小于阈值的比例（排除对角线自身距离=0）。
    """
    n = data.shape[0]
    if n <= 1:
        return 0.0
    dist_matrix = cdist(data, data, metric="euclidean")
    mask = ~np.eye(n, dtype=bool)
    return float(np.mean(dist_matrix[mask] < threshold))


def brute_force_top_k(database: np.ndarray, queries: np.ndarray, top_k: int = 10) -> tuple[np.ndarray, float]:
    """全量暴力检索，作为 Recall@K 的精确 Ground Truth 基准"""
    start = time.perf_counter()
    dists = cdist(queries, database, metric="euclidean")
    top_k_indices = np.argsort(dists, axis=1)[:, :top_k]
    elapsed = time.perf_counter() - start
    return top_k_indices, elapsed


def radius_coverage_top_k(
    database: np.ndarray,
    queries: np.ndarray,
    radius: float,
    top_k: int = 10,
) -> tuple[np.ndarray, float, float]:
    """
    模拟“受空间覆盖半径限制”的检索：
    仅在距离查询向量小于 radius 的候选子集中排序取 Top-K；
    若某查询在 radius 内不足 top_k 个点，则用该半径内所有点（按距离升序）填充，
    不足部分记为 -1（代表受限于覆盖范围而未能凑齐 top_k）。
    返回：(结果索引矩阵, 总耗时秒, 平均候选集空间覆盖率)
    """
    num_queries = queries.shape[0]
    num_docs = database.shape[0]
    results = np.full((num_queries, top_k), -1, dtype=np.int64)
    candidate_ratios = np.zeros(num_queries, dtype=np.float64)

    start = time.perf_counter()
    dists = cdist(queries, database, metric="euclidean")
    for i in range(num_queries):
        in_radius_idx = np.flatnonzero(dists[i] < radius)
        candidate_ratios[i] = len(in_radius_idx) / num_docs
        if len(in_radius_idx) > 0:
            order = np.argsort(dists[i, in_radius_idx])
            chosen = in_radius_idx[order[:top_k]]
            results[i, : len(chosen)] = chosen
    elapsed = time.perf_counter() - start

    return results, elapsed, float(np.mean(candidate_ratios))


def calc_recall_at_k(pred_indices: np.ndarray, gt_indices: np.ndarray, top_k: int = 10) -> float:
    """计算多条查询的平均 Recall@K"""
    recalls = []
    for pred, gt in zip(pred_indices, gt_indices):
        valid_pred = set(int(x) for x in pred if x >= 0)
        gt_set = set(int(x) for x in gt[:top_k])
        recalls.append(len(valid_pred & gt_set) / top_k)
    return float(np.mean(recalls))


def run_radius_coverage_experiment() -> None:
    """实验一：不同距离阈值下的空间覆盖率与检索性能对比"""
    num_points = 2000
    dimensions = 50
    num_queries = 100
    top_k = 10

    database = generate_vectors(num_points=num_points, dimensions=dimensions, seed=42)
    queries = generate_vectors(num_points=num_queries, dimensions=dimensions, seed=123)

    # 计算非自身最近邻距离均值作为尺度参考
    pw_dists = cdist(database, database, metric="euclidean")
    np.fill_diagonal(pw_dists, np.inf)
    mean_nn_dist = float(np.mean(np.min(pw_dists, axis=1)))

    gt_indices, gt_time = brute_force_top_k(database, queries, top_k=top_k)
    print(f"=== 实验一：半径覆盖率对照（数据库={num_points}条, {dimensions}维, 查询={num_queries}条, Top-{top_k}）===")
    print(f"全量暴力检索基准耗时: {gt_time * 1000:.2f} ms (平均 {gt_time / num_queries * 1000:.3f} ms/query)")
    print(f"平均最近邻距离 (Mean NN Dist): {mean_nn_dist:.4f}\n")

    # 在 50 维 [0, 1)^50 均匀分布下，点对距离集中在 ~4.0 左右，构造多档阈值观察覆盖率变化
    multipliers = [1.0, 1.08, 1.12, 1.16, 1.25]
    print(f"{'半径阈值':>10} | {'成对覆盖率':>10} | {'平均候选占比':>12} | {'Recall@10':>10} | {'总耗时(ms)':>10}")
    print("-" * 64)

    for m in multipliers:
        radius = mean_nn_dist * m
        pair_cov = compute_pairwise_coverage(database, radius)
        pred_idx, elapsed, cand_ratio = radius_coverage_top_k(database, queries, radius=radius, top_k=top_k)
        recall = calc_recall_at_k(pred_idx, gt_indices, top_k=top_k)
        print(f"{radius:10.4f} | {pair_cov:10.4f} | {cand_ratio:12.4f} | {recall:10.4f} | {elapsed * 1000:10.2f}")


def run_faiss_ivf_coverage_experiment() -> None:
    """实验二：FAISS IVF 索引中通过调整 nprobe 改变搜索空间覆盖率"""
    try:
        import faiss
    except ImportError:
        print("\n未检测到 faiss 库，跳过 IVF 索引探测覆盖率实验（如需运行可安装 faiss-cpu）。")
        return

    num_points = 10000
    dimensions = 64
    num_queries = 100
    top_k = 10
    nlist = 100  # 倒排聚类中心数量

    xb = generate_vectors(num_points=num_points, dimensions=dimensions, seed=42)
    xq = generate_vectors(num_points=num_queries, dimensions=dimensions, seed=99)

    gt_indices, _ = brute_force_top_k(xb, xq, top_k=top_k)

    quantizer = faiss.IndexFlatL2(dimensions)
    index = faiss.IndexIVFFlat(quantizer, dimensions, nlist, faiss.METRIC_L2)
    index.train(xb)
    index.add(xb)

    print(f"\n=== 实验二：FAISS IVF 探测空间覆盖率（nlist={nlist}, 库规模={num_points}, {dimensions}维）===")
    print(f"{'nprobe':>8} | {'簇覆盖率(nprobe/nlist)':>22} | {'Recall@10':>10} | {'总耗时(ms)':>10}")
    print("-" * 60)

    for nprobe in [1, 5, 10, 25, 50, 100]:
        index.nprobe = nprobe
        cluster_coverage = nprobe / nlist
        start = time.perf_counter()
        _, ivf_indices = index.search(xq, top_k)
        elapsed = time.perf_counter() - start
        recall = calc_recall_at_k(ivf_indices, gt_indices, top_k=top_k)
        print(f"{nprobe:8d} | {cluster_coverage:22.2f} | {recall:10.4f} | {elapsed * 1000:10.2f}")


if __name__ == "__main__":
    run_radius_coverage_experiment()
    run_faiss_ivf_coverage_experiment()
