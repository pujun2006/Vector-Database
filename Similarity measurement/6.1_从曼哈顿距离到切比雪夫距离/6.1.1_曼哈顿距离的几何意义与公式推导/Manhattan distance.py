import numpy as np


def manhattan_distance(point1: np.ndarray, point2: np.ndarray) -> float:
    """
    计算两个等长向量（单点）之间的曼哈顿距离 (L1 距离)
    """
    p1 = np.asarray(point1, dtype=np.float64)
    p2 = np.asarray(point2, dtype=np.float64)

    if p1.shape != p2.shape:
        raise ValueError(f"维度不匹配: point1.shape={p1.shape}, point2.shape={p2.shape}")

    return float(np.sum(np.abs(p1 - p2)))


def paired_manhattan_distances(set_a: np.ndarray, set_b: np.ndarray) -> np.ndarray:
    """
    计算两个点集对应行（i 与 i）之间的曼哈顿距离
    输入形状: (N, D) 与 (N, D) -> 输出形状: (N,)
    """
    a = np.asarray(set_a, dtype=np.float64)
    b = np.asarray(set_b, dtype=np.float64)

    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("输入点集必须为二维数组，形状为 (N, D)")
    if a.shape != b.shape:
        raise ValueError(f"两个点集形状必须相同: {a.shape} vs {b.shape}")

    return np.sum(np.abs(a - b), axis=1)


def pairwise_manhattan_matrix(set_a: np.ndarray, set_b: np.ndarray) -> np.ndarray:
    """
    计算 set_a 中每个点与 set_b 中所有点之间的成对曼哈顿距离矩阵
    输入形状: (N, D) 与 (M, D) -> 输出形状: (N, M)
    """
    a = np.asarray(set_a, dtype=np.float64)
    b = np.asarray(set_b, dtype=np.float64)

    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("输入点集必须为二维数组，形状为 (N, D)")
    if a.shape[1] != b.shape[1]:
        raise ValueError(f"特征维度 D 必须一致: {a.shape[1]} vs {b.shape[1]}")

    # 利用广播机制: (N, 1, D) - (1, M, D) -> (N, M, D) -> 在最后一维求和 -> (N, M)
    return np.sum(np.abs(a[:, np.newaxis, :] - b[np.newaxis, :, :]), axis=2)


if __name__ == "__main__":
    # 1. 数据生成
    np.random.seed(42)
    num_points_1 = 10
    num_points_2 = 6
    dimensions = 5

    point_set_1 = np.random.randint(0, 10, size=(num_points_1, dimensions))
    point_set_2_same = np.random.randint(0, 10, size=(num_points_1, dimensions))
    point_set_2_diff = np.random.randint(0, 10, size=(num_points_2, dimensions))

    # 2. 逐点计算（对应索引 i 与 i）
    distances_loop = [
        manhattan_distance(p1, p2)
        for p1, p2 in zip(point_set_1, point_set_2_same)
    ]

    # 3. 批量计算对应点对距离
    distances_paired = paired_manhattan_distances(point_set_1, point_set_2_same)

    # 4. 批量计算全两两成对距离矩阵 (10, 6)
    distance_matrix = pairwise_manhattan_matrix(point_set_1, point_set_2_diff)

    # 5. 结果验证与输出
    assert np.allclose(distances_loop, distances_paired), "逐点与批量结果不一致"

    print("点集1 (前3行):")
    print(point_set_1[:3])
    print("\n对应点对曼哈顿距离 (形状:", distances_paired.shape, "):")
    print(distances_paired)
    print("\n全两两成对曼哈顿距离矩阵 (形状:", distance_matrix.shape, "):")
    print(distance_matrix)
