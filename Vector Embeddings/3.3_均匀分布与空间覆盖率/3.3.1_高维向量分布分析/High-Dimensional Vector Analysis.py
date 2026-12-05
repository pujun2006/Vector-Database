import numpy as np
from scipy.spatial.distance import cdist


def generate_high_dim_vectors(
    num_points: int = 500,
    dimensions: int = 50,
    seed: int = 42,
) -> np.ndarray:
    """生成随机高维向量（默认 [0, 1) 均匀分布）。"""
    rng = np.random.default_rng(seed)
    return rng.random((num_points, dimensions))


def _upper_triangle_values(matrix: np.ndarray) -> np.ndarray:
    """提取方阵严格上三角（i < j）元素，排除自身对角线与重复对。"""
    n = matrix.shape[0]
    if n < 2:
        return np.array([], dtype=np.float64)
    row_idx, col_idx = np.triu_indices(n, k=1)
    return matrix[row_idx, col_idx]


def summarize_array(values: np.ndarray) -> dict[str, float]:
    """计算一维分布的核心统计量（均值、标准差、变异系数、分位数与极值）。"""
    if values.size == 0:
        return {
            "mean": np.nan,
            "std": np.nan,
            "cv": np.nan,
            "min": np.nan,
            "p5": np.nan,
            "p50": np.nan,
            "p95": np.nan,
            "max": np.nan,
        }
    mean_val = float(np.mean(values))
    std_val = float(np.std(values))
    cv_val = float(std_val / mean_val) if abs(mean_val) > 1e-12 else np.nan
    p5, p50, p95 = np.percentile(values, [5, 50, 95])
    return {
        "mean": mean_val,
        "std": std_val,
        "cv": cv_val,
        "min": float(np.min(values)),
        "p5": float(p5),
        "p50": float(p50),
        "p95": float(p95),
        "max": float(np.max(values)),
    }


def compute_effective_rank(vectors: np.ndarray) -> tuple[float, np.ndarray]:
    """
    基于中心化后奇异值分布计算有效维度（Effective Rank / 熵维度），
    衡量信息是均匀分布在各维度还是集中在少数主方向。
    """
    centered = vectors - np.mean(vectors, axis=0, keepdims=True)
    singular_values = np.linalg.svd(centered, compute_uv=False)
    positive_sv = singular_values[singular_values > 1e-12]
    if positive_sv.size == 0:
        return 0.0, singular_values

    # 将奇异值归一化为概率分布，计算香农熵的指数作为有效秩
    probs = positive_sv / np.sum(positive_sv)
    entropy = -np.sum(probs * np.log(probs))
    effective_dim = float(np.exp(entropy))
    return effective_dim, singular_values


def analyze_vector_distribution(vectors: np.ndarray, name: str = "高维向量集") -> dict:
    """对给定向量矩阵 [num_points, dimensions] 执行完整分布分析并打印报告。"""
    vectors = np.asarray(vectors, dtype=np.float64)
    if vectors.ndim != 2 or vectors.shape[0] < 2 or vectors.shape[1] < 1:
        raise ValueError("vectors 必须是形状为 [N, D] 且 N >= 2, D >= 1 的二维数组。")

    num_points, dimensions = vectors.shape

    # 1. 每个维度的方差
    variances = np.var(vectors, axis=0)
    var_summary = summarize_array(variances)

    # 2. 向量 L2 范数分布
    norms = np.linalg.norm(vectors, axis=1)
    norm_summary = summarize_array(norms)

    # 3. 欧氏距离分布（仅统计 i < j 的非零成对距离）
    pairwise_distances = cdist(vectors, vectors, metric="euclidean")
    upper_dist = _upper_triangle_values(pairwise_distances)
    dist_summary = summarize_array(upper_dist)

    # 4. 每个向量的最近邻与最远邻欧氏距离
    dist_no_self = pairwise_distances.copy()
    np.fill_diagonal(dist_no_self, np.inf)
    nearest_distances = np.min(dist_no_self, axis=1)

    dist_no_self_neg = pairwise_distances.copy()
    np.fill_diagonal(dist_no_self_neg, -np.inf)
    farthest_distances = np.max(dist_no_self_neg, axis=1)

    mean_nearest_distance = float(np.mean(nearest_distances))
    mean_farthest_distance = float(np.mean(farthest_distances))
    nn_to_farthest_ratio = (
        float(mean_nearest_distance / mean_farthest_distance)
        if mean_farthest_distance > 1e-12
        else np.nan
    )

    # 5. 余弦相似度分布（归一化后计算 i < j 成对余弦相似度）
    safe_norms = np.clip(norms[:, None], 1e-12, None)
    unit_vectors = vectors / safe_norms
    cos_sim_matrix = np.clip(unit_vectors @ unit_vectors.T, -1.0, 1.0)
    upper_cos = _upper_triangle_values(cos_sim_matrix)
    cos_summary = summarize_array(upper_cos)

    # 6. 有效维度与奇异值谱
    effective_dim, singular_values = compute_effective_rank(vectors)

    print(f"================ {name}（样本数={num_points}, 维度={dimensions}） ================")
    print("1. 各维度方差统计:", {k: round(v, 5) for k, v in var_summary.items()})
    print("   前 10 个维度方差:", np.round(variances[:10], 5))

    print("2. 向量 L2 范数统计:", {k: round(v, 5) for k, v in norm_summary.items()})

    print("3. 成对欧氏距离统计（不含对角线）:", {k: round(v, 5) for k, v in dist_summary.items()})
    print(f"   最近邻距离均值: {mean_nearest_distance:.5f} | 最远邻距离均值: {mean_farthest_distance:.5f}")
    print(f"   最近邻/最远邻均值比: {nn_to_farthest_ratio:.5f}（越接近 1 表示相对距离越集中）")

    print("4. 成对余弦相似度统计（不含对角线）:", {k: round(v, 5) for k, v in cos_summary.items()})
    print(
        f"5. 有效维度（Effective Rank）: {effective_dim:.2f} / {dimensions} "
        f"（占比 {effective_dim / dimensions:.1%}）"
    )
    print("   前 8 个奇异值:", np.round(singular_values[:8], 4))

    return {
        "variances": variances,
        "var_summary": var_summary,
        "norms": norms,
        "norm_summary": norm_summary,
        "pairwise_distances": pairwise_distances,
        "dist_summary": dist_summary,
        "nearest_distances": nearest_distances,
        "farthest_distances": farthest_distances,
        "nn_to_farthest_ratio": nn_to_farthest_ratio,
        "cos_sim_matrix": cos_sim_matrix,
        "cos_summary": cos_summary,
        "effective_dim": effective_dim,
        "singular_values": singular_values,
    }


def run_dimension_sweep(
    dims: tuple[int, ...] = (2, 10, 50, 200, 768),
    num_points: int = 500,
    seed: int = 42,
) -> None:
    """对比不同维度下成对距离变异系数、最近邻/最远邻比值与随机余弦相似度。"""
    print("\n================ 多维度对比扫描 ================")
    print(f"{'维度D':>6} | {'距离CV':>8} | {'近邻/远邻比':>11} | {'余弦均值':>9} | {'余弦P95':>8}")
    print("-" * 58)

    for idx, d in enumerate(dims):
        vecs = generate_high_dim_vectors(num_points=num_points, dimensions=d, seed=seed + idx)
        dist_mat = cdist(vecs, vecs, metric="euclidean")
        upper_dist = _upper_triangle_values(dist_mat)
        dist_stat = summarize_array(upper_dist)

        dist_no_self = dist_mat.copy()
        np.fill_diagonal(dist_no_self, np.inf)
        mean_nn = float(np.mean(np.min(dist_no_self, axis=1)))

        dist_no_self_neg = dist_mat.copy()
        np.fill_diagonal(dist_no_self_neg, -np.inf)
        mean_fn = float(np.mean(np.max(dist_no_self_neg, axis=1)))
        nn_fn_ratio = mean_nn / mean_fn if mean_fn > 1e-12 else np.nan

        norms = np.clip(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-12, None)
        unit_vecs = vecs / norms
        cos_mat = np.clip(unit_vecs @ unit_vecs.T, -1.0, 1.0)
        cos_stat = summarize_array(_upper_triangle_values(cos_mat))

        print(
            f"{d:>6} | {dist_stat['cv']:>8.4f} | {nn_fn_ratio:>11.4f} | "
            f"{cos_stat['mean']:>9.4f} | {cos_stat['p95']:>8.4f}"
        )


def main():
    # 1. 生成 50 维随机向量数据并执行完整分布分析
    high_dim_vectors = generate_high_dim_vectors(num_points=500, dimensions=50, seed=42)
    analyze_vector_distribution(high_dim_vectors, name="50维均匀随机向量分析")

    # 2. 跨维度对比，观察随维度上升的距离集中与方向分布变化
    run_dimension_sweep(dims=(2, 10, 50, 200, 768), num_points=500, seed=42)


if __name__ == "__main__":
    main()
