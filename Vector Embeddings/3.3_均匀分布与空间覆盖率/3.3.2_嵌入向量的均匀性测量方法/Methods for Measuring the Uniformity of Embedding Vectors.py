import numpy as np
from scipy.spatial.distance import cdist


def generate_high_dim_vectors(
    num_points: int = 500,
    dimensions: int = 50,
    seed: int = 42,
) -> np.ndarray:
    """生成高维向量数据（默认 [0, 1) 均匀分布）。"""
    rng = np.random.default_rng(seed)
    return rng.random((num_points, dimensions))


def l2_normalize_vectors(vectors: np.ndarray, eps: float = 1e-12) -> tuple[np.ndarray, np.ndarray]:
    """计算向量 L2 范数并返回单位球面归一化向量。"""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    safe_norms = np.clip(norms, eps, None)
    return vectors / safe_norms, norms.squeeze(axis=1)


def _upper_triangle_values(matrix: np.ndarray) -> np.ndarray:
    """提取方阵严格上三角（i < j）元素，排除对角线自身与重复对。"""
    n = matrix.shape[0]
    if n < 2:
        return np.array([], dtype=np.float64)
    row_idx, col_idx = np.triu_indices(n, k=1)
    return matrix[row_idx, col_idx]


def compute_gaussian_uniformity(unit_vectors: np.ndarray, t: float = 2.0) -> float:
    """
    计算单位超球面上基于高斯核对数势能的均匀性指标：
    log( mean_{i < j} exp(-t * ||z_i - z_j||^2) )
    值越低（越负），表示点在单位球面上分布越分散、均匀。
    """
    n = unit_vectors.shape[0]
    if n < 2:
        return float("nan")
    sq_dist_matrix = cdist(unit_vectors, unit_vectors, metric="sqeuclidean")
    upper_sq_dist = _upper_triangle_values(sq_dist_matrix)
    potentials = np.exp(-t * upper_sq_dist)
    return float(np.log(np.clip(np.mean(potentials), 1e-12, None)))


def compute_effective_rank(vectors: np.ndarray) -> tuple[float, np.ndarray]:
    """
    基于中心化后奇异值熵计算有效维度（Effective Rank），
    衡量信息是否均匀分布在各正交方向。
    """
    centered = vectors - np.mean(vectors, axis=0, keepdims=True)
    singular_values = np.linalg.svd(centered, compute_uv=False)
    positive_sv = singular_values[singular_values > 1e-12]
    if positive_sv.size == 0:
        return 0.0, singular_values
    probs = positive_sv / np.sum(positive_sv)
    entropy = -np.sum(probs * np.log(probs))
    return float(np.exp(entropy)), singular_values


def evaluate_embedding_uniformity(
    vectors: np.ndarray,
    coverage_multiplier: float = 1.5,
    t: float = 2.0,
    name: str = "高维向量集",
) -> dict:
    """综合评估原始距离统计与单位超球面均匀性指标。"""
    vectors = np.asarray(vectors, dtype=np.float64)
    if vectors.ndim != 2 or vectors.shape[0] < 2 or vectors.shape[1] < 1:
        raise ValueError("vectors 必须是形状为 [N, D] 且 N >= 2, D >= 1 的二维数组。")

    num_points, dimensions = vectors.shape

    # 1. 原始空间最近邻距离分析
    pairwise_distances = cdist(vectors, vectors, metric="euclidean")
    dist_no_self = pairwise_distances.copy()
    np.fill_diagonal(dist_no_self, np.inf)

    nearest_distances = np.min(dist_no_self, axis=1)
    mean_nearest_distance = float(np.mean(nearest_distances))
    variance_nearest_distance = float(np.var(nearest_distances))

    # 2. 严格上三角成对距离变异系数（排除对角线 0）
    upper_distances = _upper_triangle_values(pairwise_distances)
    mean_distance = float(np.mean(upper_distances))
    std_distance = float(np.std(upper_distances))
    distance_variation_ratio = float(std_distance / mean_distance) if mean_distance > 1e-12 else float("nan")

    # 3. 局部阈值覆盖率（严格上三角距离小于 threshold 的比例）
    threshold = mean_nearest_distance * coverage_multiplier
    coverage = float(np.mean(upper_distances < threshold))

    # 4. 单位超球面归一化、余弦相似度与高斯核势能均匀性
    unit_vectors, norms = l2_normalize_vectors(vectors)
    cos_sim_matrix = np.clip(unit_vectors @ unit_vectors.T, -1.0, 1.0)
    upper_cos = _upper_triangle_values(cos_sim_matrix)
    mean_cos_sim = float(np.mean(upper_cos))
    std_cos_sim = float(np.std(upper_cos))

    mean_unit_vec = np.mean(unit_vectors, axis=0)
    mean_resultant_length = float(np.linalg.norm(mean_unit_vec))
    gaussian_uniformity = compute_gaussian_uniformity(unit_vectors, t=t)

    # 5. 谱分布有效维度
    effective_dim, singular_values = compute_effective_rank(vectors)

    print(f"================ {name}（N={num_points}, D={dimensions}） ================")
    print(f"最近邻距离的均值: {mean_nearest_distance:.6f}")
    print(f"最近邻距离的方差: {variance_nearest_distance:.6f}")
    print(f"距离分布的变异系数（i < j）: {distance_variation_ratio:.6f}")
    print(f"空间覆盖率（阈值 {coverage_multiplier} 倍最近邻距离, i < j）: {coverage:.6f}")
    print(f"原始 L2 范数均值 / 标准差: {np.mean(norms):.6f} / {np.std(norms):.6f}")
    print(f"成对余弦相似度均值 / 标准差（i < j）: {mean_cos_sim:.6f} / {std_cos_sim:.6f}")
    print(f"单位向量均值模长（越接近 0 越各向同性）: {mean_resultant_length:.6f}")
    print(f"高斯核对数势能均匀性（t={t}，越低越均匀）: {gaussian_uniformity:.6f}")
    print(f"有效维度（Effective Rank）: {effective_dim:.2f} / {dimensions} ({effective_dim / dimensions:.1%})")

    return {
        "nearest_distances": nearest_distances,
        "mean_nearest_distance": mean_nearest_distance,
        "variance_nearest_distance": variance_nearest_distance,
        "distance_variation_ratio": distance_variation_ratio,
        "coverage": coverage,
        "mean_cos_sim": mean_cos_sim,
        "std_cos_sim": std_cos_sim,
        "mean_resultant_length": mean_resultant_length,
        "gaussian_uniformity": gaussian_uniformity,
        "effective_dim": effective_dim,
        "singular_values": singular_values,
    }


def main():
    high_dim_vectors = generate_high_dim_vectors(num_points=500, dimensions=50, seed=42)
    evaluate_embedding_uniformity(high_dim_vectors, name="50维高维向量均匀性评估")


if __name__ == "__main__":
    main()
