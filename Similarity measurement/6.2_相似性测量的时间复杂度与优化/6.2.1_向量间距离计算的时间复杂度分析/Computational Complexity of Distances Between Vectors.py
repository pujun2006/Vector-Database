import time
import numpy as np
from scipy.spatial.distance import cdist


def benchmark_pairwise_euclidean(data: np.ndarray, repeats: int = 5) -> float:
    """
    多次运行 cdist 计算全量成对欧氏距离，返回单次平均耗时（秒）。
    理论时间复杂度: O(N^2 * D)，空间复杂度: O(N^2)。
    """
    if data.ndim != 2 or data.shape[0] == 0 or data.shape[1] == 0:
        raise ValueError(f"输入必须为非空二维数组 (N, D)，当前形状为 {data.shape}")

    # 预热一次，减少首次调用初始化干扰
    _ = cdist(data, data, metric="euclidean")

    elapsed_list = []
    for _ in range(repeats):
        start = time.perf_counter()
        _ = cdist(data, data, metric="euclidean")
        elapsed_list.append(time.perf_counter() - start)

    return float(np.mean(elapsed_list))


def run_n_scaling_experiment(n_values: list[int], dim: int = 50, seed: int = 42) -> None:
    """
    固定维度 D，测试样本数 N 增长对耗时的影响（期望随 N^2 增长）。
    """
    rng = np.random.default_rng(seed)
    print(f"=== 实验 1：固定维度 D={dim}，测试样本数 N 的增长 (预期 ~ O(N^2)) ===")
    header = f"{'N':<8} {'D':<6} {'Pairs (N^2)':<14} {'Avg Time (ms)':<16} {'Time Ratio':<12} {'N^2 Ratio':<12}"
    print(header)
    print("-" * len(header))

    prev_time = None
    prev_n = None
    for n in n_values:
        data = rng.random((n, dim))
        avg_sec = benchmark_pairwise_euclidean(data, repeats=5)
        avg_ms = avg_sec * 1000.0
        pairs = n * n

        if prev_time is not None and prev_time > 0 and prev_n is not None:
            time_ratio_str = f"{avg_sec / prev_time:.2f}x"
            n2_ratio_str = f"{(n / prev_n) ** 2:.2f}x"
        else:
            time_ratio_str = "baseline"
            n2_ratio_str = "baseline"

        print(f"{n:<8} {dim:<6} {pairs:<14} {avg_ms:<16.4f} {time_ratio_str:<12} {n2_ratio_str:<12}")
        prev_time = avg_sec
        prev_n = n


def run_d_scaling_experiment(d_values: list[int], n: int = 500, seed: int = 42) -> None:
    """
    固定样本数 N，测试维度 D 增长对耗时的影响（期望随 D 线性增长）。
    """
    rng = np.random.default_rng(seed)
    print(f"\n=== 实验 2：固定样本数 N={n}，测试维度 D 的增长 (预期 ~ O(D)) ===")
    header = f"{'N':<8} {'D':<6} {'Work (N^2*D)':<16} {'Avg Time (ms)':<16} {'Time Ratio':<12} {'D Ratio':<12}"
    print(header)
    print("-" * len(header))

    prev_time = None
    prev_d = None
    for d in d_values:
        data = rng.random((n, d))
        avg_sec = benchmark_pairwise_euclidean(data, repeats=5)
        avg_ms = avg_sec * 1000.0
        work = n * n * d

        if prev_time is not None and prev_time > 0 and prev_d is not None:
            time_ratio_str = f"{avg_sec / prev_time:.2f}x"
            d_ratio_str = f"{d / prev_d:.2f}x"
        else:
            time_ratio_str = "baseline"
            d_ratio_str = "baseline"

        print(f"{n:<8} {d:<6} {work:<16} {avg_ms:<16.4f} {time_ratio_str:<12} {d_ratio_str:<12}")
        prev_time = avg_sec
        prev_d = d


if __name__ == "__main__":
    run_n_scaling_experiment(n_values=[100, 200, 400, 800, 1600], dim=50, seed=42)
    run_d_scaling_experiment(d_values=[16, 32, 64, 128, 256], n=500, seed=42)
