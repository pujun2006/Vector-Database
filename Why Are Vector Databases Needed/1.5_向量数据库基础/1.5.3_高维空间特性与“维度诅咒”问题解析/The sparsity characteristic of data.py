import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from sklearn.metrics.pairwise import euclidean_distances

# 1. 固定随机种子，保证实验可复现
np.random.seed(42)


def generate_data(dimensions: int, num_points: int = 1000) -> np.ndarray:
    """在 [0, 1]^d 超立方体中均匀采样生成指定维度的随机数据点"""
    return np.random.rand(num_points, dimensions)


def calculate_pairwise_distances(data: np.ndarray) -> np.ndarray:
    """计算所有不同点对之间的欧氏距离（仅取上三角，排除对角线自身距离 0）"""
    dist_matrix = euclidean_distances(data, data)
    upper_tri_indices = np.triu_indices(data.shape[0], k=1)
    return dist_matrix[upper_tri_indices]


def analyze_sparsity_and_distribution(
    dimensions_list: list[int],
    num_points: int = 1000,
    neighbor_radius: float = 0.8,
) -> list[dict]:
    """
    分析不同维度下的距离分布与高维稀疏性指标：
    - 平均距离 / 距离标准差（绝对尺度随维度增长）
    - 变异系数 (std / mean) 与相对极差 ((d_max - d_min) / d_min)（观察距离集中趋势）
    - 固定半径 neighbor_radius 内的平均邻居数（直接体现局部邻域稀疏性）
    """
    results = []
    for dim in dimensions_list:
        data = generate_data(dim, num_points)
        dist_matrix = euclidean_distances(data, data)

        # 提取严格不同的点对距离 (i < j)
        pairwise_dists = dist_matrix[np.triu_indices(num_points, k=1)]

        mean_dist = float(np.mean(pairwise_dists))
        std_dist = float(np.std(pairwise_dists))
        cv_dist = std_dist / mean_dist if mean_dist > 0 else 0.0

        min_dist = float(np.min(pairwise_dists))
        max_dist = float(np.max(pairwise_dists))
        rel_range = (max_dist - min_dist) / min_dist if min_dist > 0 else 0.0

        # 统计每个点在指定半径内的邻居数（排除自身，即 0 < dist <= radius）
        neighbor_counts = np.sum(
            (dist_matrix > 0) & (dist_matrix <= neighbor_radius), axis=1
        )
        avg_neighbors = float(np.mean(neighbor_counts))

        record = {
            "dim": dim,
            "mean_dist": mean_dist,
            "std_dist": std_dist,
            "cv_dist": cv_dist,
            "rel_range": rel_range,
            "avg_neighbors": avg_neighbors,
        }
        results.append(record)

        print(
            f"维度: {dim:3d} | 平均距离: {mean_dist:.4f} | 标准差: {std_dist:.4f} | "
            f"CV(std/mean): {cv_dist:.4f} | 相对极差: {rel_range:.4f} | "
            f"半径 {neighbor_radius} 内平均邻居数: {avg_neighbors:.2f}"
        )

    return results


def plot_sparsity_metrics(results: list[dict], neighbor_radius: float = 0.8) -> None:
    """绘制维度对距离尺度、距离集中度与局部邻域稀疏性的影响"""
    dims = [r["dim"] for r in results]
    mean_dists = [r["mean_dist"] for r in results]
    cv_dists = [r["cv_dist"] for r in results]
    rel_ranges = [r["rel_range"] for r in results]
    avg_neighbors = [r["avg_neighbors"] for r in results]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle("High-Dimensional Sparsity & Distance Distribution Analysis", fontsize=14)

    # 子图 1：平均点对距离随维度变化（近似随 sqrt(d) 增长）
    axes[0, 0].plot(dims, mean_dists, marker="o")
    axes[0, 0].set_title("Mean Pairwise Distance vs. Dimension")
    axes[0, 0].set_xlabel("Dimension (d)")
    axes[0, 0].set_ylabel("Mean Distance")
    axes[0, 0].grid(True)

    # 子图 2：变异系数 (CV = std / mean) 随维度变化
    axes[0, 1].plot(dims, cv_dists, marker="s")
    axes[0, 1].set_title("Coefficient of Variation (std / mean) vs. Dimension")
    axes[0, 1].set_xlabel("Dimension (d)")
    axes[0, 1].set_ylabel("CV (std / mean)")
    axes[0, 1].grid(True)

    # 子图 3：相对极差 ((max - min) / min) 随维度变化
    axes[1, 0].plot(dims, rel_ranges, marker="^")
    axes[1, 0].set_title("Relative Distance Range ((max - min) / min) vs. Dimension")
    axes[1, 0].set_xlabel("Dimension (d)")
    axes[1, 0].set_ylabel("Relative Range")
    axes[1, 0].grid(True)

    # 子图 4：固定半径邻域内的平均邻居数（直接反映局部稀疏性）
    axes[1, 1].plot(dims, avg_neighbors, marker="d")
    axes[1, 1].set_title(f"Avg Neighbors Within Radius r = {neighbor_radius}")
    axes[1, 1].set_xlabel("Dimension (d)")
    axes[1, 1].set_ylabel("Average Neighbor Count")
    axes[1, 1].grid(True)

    plt.tight_layout()
    plt.show()


def plot_2d_comparison(num_points: int = 200) -> None:
    """补充：2D 均匀分布与中心圆域内点的对比示意"""
    data_2d = generate_data(2, num_points)
    # 以 (0.5, 0.5) 为圆心、半径 0.5 的内切圆掩码
    inside_circle = (data_2d[:, 0] - 0.5) ** 2 + (data_2d[:, 1] - 0.5) ** 2 <= 0.25

    plt.figure(figsize=(6, 6))
    plt.scatter(
        data_2d[inside_circle, 0],
        data_2d[inside_circle, 1],
        alpha=0.7,
        label="Inside Inscribed Circle",
    )
    plt.scatter(
        data_2d[~inside_circle, 0],
        data_2d[~inside_circle, 1],
        alpha=0.7,
        label="Outside Circle (Corner Region)",
    )
    plt.title("2D Uniform Samples: Inscribed Circle vs. Corners")
    plt.xlabel("X1")
    plt.ylabel("X2")
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.gca().set_aspect("equal", adjustable="box")
    plt.legend()
    plt.grid(True)
    plt.show()


if __name__ == "__main__":
    dimensions_list = [2, 5, 10, 50, 100]
    radius_threshold = 0.8
    summary_results = analyze_sparsity_and_distribution(
        dimensions_list=dimensions_list,
        num_points=1000,
        neighbor_radius=radius_threshold,
    )
    plot_sparsity_metrics(summary_results, neighbor_radius=radius_threshold)
    plot_2d_comparison(num_points=200)
