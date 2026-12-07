import numpy as np
from scipy.spatial.distance import chebyshev, cityblock, euclidean


def validate_inputs(point_set: np.ndarray, target_point: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    校验并统一输入点集与目标点的形状与维度。
    返回:
        pts: 形状为 (N, D) 的二维数组
        tgt: 形状为 (D,) 的一维向量
    """
    pts = np.asarray(point_set)
    tgt = np.asarray(target_point)

    if pts.ndim != 2 or pts.shape[0] == 0 or pts.shape[1] == 0:
        raise ValueError(f"point_set 必须为非空二维数组 (N, D)，当前形状为 {pts.shape}")

    # 支持 target_point 传入 (D,) 或 (1, D)
    if tgt.ndim == 2 and tgt.shape[0] == 1:
        tgt_1d = tgt[0]
    elif tgt.ndim == 1:
        tgt_1d = tgt
    else:
        raise ValueError(f"target_point 形状非法: {tgt.shape}，期望 (D,) 或 (1, D)")

    if pts.shape[1] != tgt_1d.shape[0]:
        raise ValueError(f"特征维度不一致: point_set 为 {pts.shape[1]} 维，target_point 为 {tgt_1d.shape[0]} 维")

    return pts, tgt_1d


def calculate_distances(point_set: np.ndarray, target_point: np.ndarray) -> list[dict[str, float]]:
    """
    计算点集中每个点到目标点的欧氏距离、曼哈顿距离和切比雪夫距离。
    """
    pts, tgt = validate_inputs(point_set, target_point)

    results: list[dict[str, float]] = []
    for point in pts:
        results.append({
            "euclidean": float(euclidean(point, tgt)),
            "manhattan": float(cityblock(point, tgt)),
            "chebyshev": float(chebyshev(point, tgt)),
        })
    return results


def format_aligned_table(distances: list[dict[str, float]]) -> str:
    """
    使用纯 ASCII 表头避免中英文全角宽度导致的终端列错位。
    """
    header = f"{'Index':<8} {'Euclidean (L2)':<18} {'Manhattan (L1)':<18} {'Chebyshev (L_inf)':<18}"
    lines = [header, "-" * len(header)]
    for idx, item in enumerate(distances):
        lines.append(
            f"{idx:<8} {item['euclidean']:<18.4f} {item['manhattan']:<18.4f} {item['chebyshev']:<18.4f}"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    np.random.seed(42)
    num_points = 5
    dimensions = 3

    point_set = np.random.randint(0, 10, size=(num_points, dimensions))
    target_point = np.random.randint(0, 10, size=(1, dimensions))

    distances = calculate_distances(point_set, target_point)

    print("点集 (N x D):")
    print(point_set)
    print("\n目标点 (D,):")
    print(validate_inputs(point_set, target_point)[1])
    print("\n各点到目标点的距离对比:")
    print(format_aligned_table(distances))
