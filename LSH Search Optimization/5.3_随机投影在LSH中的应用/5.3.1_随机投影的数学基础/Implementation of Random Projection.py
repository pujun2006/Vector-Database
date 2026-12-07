import numpy as np
from sklearn.random_projection import (
    GaussianRandomProjection,
    SparseRandomProjection,
    johnson_lindenstrauss_min_dim,
)


def gaussian_random_projection(X: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """
    高斯随机投影：Z = (1 / sqrt(k)) * X @ R，其中 R_ij ~ N(0, 1)。
    保证 E[||z_i - z_j||_2^2] = ||x_i - x_j||_2^2。
    """
    _, d = X.shape
    r_matrix = rng.standard_normal(size=(d, k))
    return (X @ r_matrix) / np.sqrt(k)


def achlioptas_sparse_projection(X: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """
    Achlioptas 稀疏随机投影：
    条目以概率 1/6 取 +sqrt(3)，1/6 取 -sqrt(3)，2/3 取 0。
    均值为 0，方差为 (1/6)*3 + (1/6)*3 = 1，缩放因子为 1 / sqrt(k)。
    """
    _, d = X.shape
    u = rng.random(size=(d, k))
    r_sparse = np.zeros((d, k), dtype=np.float64)
    scale_entry = np.sqrt(3.0)
    r_sparse[u < (1.0 / 6.0)] = scale_entry
    r_sparse[(u >= (1.0 / 6.0)) & (u < (1.0 / 3.0))] = -scale_entry
    return (X @ r_sparse) / np.sqrt(k)


def pairwise_distance_ratios(X_orig: np.ndarray, X_proj: np.ndarray, num_pairs: int = 2000,
                             rng: np.random.Generator | None = None) -> np.ndarray:
    """
    随机抽取 num_pairs 个点对，计算投影后欧氏距离与原始欧氏距离的比值：
    ratio = ||z_i - z_j||_2 / ||x_i - x_j||_2
    若平方距离满足 (1 - eps) * d^2 <= d_proj^2 <= (1 + eps) * d^2，
    则距离比值落在 [sqrt(1 - eps), sqrt(1 + eps)] 内。
    """
    if rng is None:
        rng = np.random.default_rng(0)
    n = X_orig.shape[0]
    idx_a = rng.integers(0, n, size=num_pairs)
    idx_b = rng.integers(0, n, size=num_pairs)
    mask = idx_a != idx_b
    idx_a, idx_b = idx_a[mask], idx_b[mask]

    d_orig = np.linalg.norm(X_orig[idx_a] - X_orig[idx_b], axis=1)
    d_proj = np.linalg.norm(X_proj[idx_a] - X_proj[idx_b], axis=1)
    valid = d_orig > 1e-12
    return d_proj[valid] / d_orig[valid]


def main() -> None:
    rng = np.random.default_rng(42)

    # 1. 数据生成与 JL 理论维度界
    num_points = 1000
    high_dim = 500
    eps = 0.2
    jl_min_k = johnson_lindenstrauss_min_dim(n_samples=num_points, eps=eps)
    low_dim = min(jl_min_k, high_dim - 1)  # 保证降维意义，同时展示实际维度界

    X = rng.random((num_points, high_dim))

    print(f"样本数 N = {num_points}, 原始维度 D = {high_dim}, 目标畸变参数 eps = {eps}")
    print(f"JL 理论最小维度下界 k_min (sklearn 默认 delta=0.1) = {jl_min_k}")
    print(f"本次实验选用目标维度 k = {low_dim}\n")

    # 2. 单对点距离对比（含未缩放对照、正确高斯投影、稀疏投影、sklearn 实现）
    d_orig_pair = np.linalg.norm(X[0] - X[1])

    # 未除 sqrt(k) 的错误缩放对照
    Z_unscaled = X @ rng.standard_normal(size=(high_dim, low_dim))
    d_unscaled_pair = np.linalg.norm(Z_unscaled[0] - Z_unscaled[1])

    # 正确缩放的高斯随机投影
    Z_gauss = gaussian_random_projection(X, low_dim, rng)
    d_gauss_pair = np.linalg.norm(Z_gauss[0] - Z_gauss[1])

    # Achlioptas 稀疏随机投影
    Z_sparse = achlioptas_sparse_projection(X, low_dim, rng)
    d_sparse_pair = np.linalg.norm(Z_sparse[0] - Z_sparse[1])

    # sklearn 高斯随机投影
    Z_sk_gauss = GaussianRandomProjection(n_components=low_dim, random_state=42).fit_transform(X)
    d_sk_gauss_pair = np.linalg.norm(Z_sk_gauss[0] - Z_sk_gauss[1])

    # sklearn 稀疏随机投影（默认 density="auto" -> 1 / sqrt(D)）
    Z_sk_sparse = SparseRandomProjection(n_components=low_dim, random_state=42).fit_transform(X)
    d_sk_sparse_pair = np.linalg.norm(Z_sk_sparse[0] - Z_sk_sparse[1])

    print("--- 单对点 (样本 0 与 样本 1) 距离对比 ---")
    print(f"原始高维距离:                  {d_orig_pair:.6f}")
    print(f"未乘 1/sqrt(k) 错误缩放距离:   {d_unscaled_pair:.6f}  (比值: {d_unscaled_pair / d_orig_pair:.4f}, 理论约 sqrt(k)={np.sqrt(low_dim):.4f})")
    print(f"自定义高斯投影距离:            {d_gauss_pair:.6f}  (比值: {d_gauss_pair / d_orig_pair:.4f})")
    print(f"自定义 Achlioptas 稀疏投影距离: {d_sparse_pair:.6f}  (比值: {d_sparse_pair / d_orig_pair:.4f})")
    print(f"sklearn GaussianRandomProjection:{d_sk_gauss_pair:.6f}  (比值: {d_sk_gauss_pair / d_orig_pair:.4f})")
    print(f"sklearn SparseRandomProjection:  {d_sk_sparse_pair:.6f}  (比值: {d_sk_sparse_pair / d_orig_pair:.4f})\n")

    # 3. 多点对距离保持统计验证
    low_bound = np.sqrt(1.0 - eps)
    high_bound = np.sqrt(1.0 + eps)
    ratios = pairwise_distance_ratios(X, Z_gauss, num_pairs=5000, rng=rng)
    within_band = np.mean((ratios >= low_bound) & (ratios <= high_bound))

    print("--- 多点对距离保持统计（高斯投影） ---")
    print(f"距离比值均值: {np.mean(ratios):.4f} (理想值 1.0000)")
    print(f"距离比值标准差: {np.std(ratios):.4f}")
    print(f"落在 [{low_bound:.4f}, {high_bound:.4f}] 区间内的点对比例: {within_band * 100:.2f}%\n")

    # 4. 随目标维度 k 增大，距离比值方差的收敛趋势
    print("--- 目标维度 k 对距离保持精度的影响 ---")
    for k_test in [10, 50, 150, 300, low_dim]:
        z_k = gaussian_random_projection(X, k_test, rng)
        r_k = pairwise_distance_ratios(X, z_k, num_pairs=3000, rng=rng)
        print(f"k = {k_test:4d} | 均值 = {np.mean(r_k):.4f} | 标准差 = {np.std(r_k):.4f} | "
              f"落在 [0.9, 1.1] 比例 = {np.mean((r_k >= 0.9) & (r_k <= 1.1)) * 100:.2f}%")


if __name__ == "__main__":
    main()
