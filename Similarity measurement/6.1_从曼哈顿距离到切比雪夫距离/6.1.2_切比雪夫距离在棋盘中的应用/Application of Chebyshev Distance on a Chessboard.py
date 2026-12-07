import numpy as np


def chebyshev_distance(point1: np.ndarray, point2: np.ndarray) -> int:
    """
    计算两个二维棋盘坐标之间的切比雪夫距离（即国王最少步数）
    """
    p1 = np.asarray(point1, dtype=np.int64)
    p2 = np.asarray(point2, dtype=np.int64)

    if p1.shape != p2.shape:
        raise ValueError(f"坐标维度不匹配: {p1.shape} vs {p2.shape}")

    return int(np.max(np.abs(p1 - p2)))


def validate_board_coords(coords: np.ndarray, board_size: int = 8) -> None:
    """
    校验坐标是否落在 [0, board_size) 的棋盘范围内
    """
    arr = np.asarray(coords)
    if np.any(arr < 0) or np.any(arr >= board_size):
        raise ValueError(f"存在超出 {board_size}x{board_size} 棋盘范围的坐标:\n{arr}")


def batch_king_steps(points: np.ndarray, target: np.ndarray, board_size: int = 8) -> np.ndarray:
    """
    批量计算多个棋盘点到达目标点所需的国王最少步数（切比雪夫距离）
    points 形状: (N, 2), target 形状: (2,) 或 (1, 2) -> 输出形状: (N,)
    """
    pts = np.asarray(points, dtype=np.int64)
    tgt = np.asarray(target, dtype=np.int64).reshape(1, -1)

    if pts.ndim != 2 or pts.shape[1] != 2 or tgt.shape[1] != 2:
        raise ValueError("棋盘坐标必须为二维点集 (N, 2) 与目标点 (2,)")

    validate_board_coords(pts, board_size=board_size)
    validate_board_coords(tgt, board_size=board_size)

    return np.max(np.abs(pts - tgt), axis=1)


def build_king_distance_board(target: np.ndarray, board_size: int = 8) -> np.ndarray:
    """
    生成整张 board_size x board_size 棋盘上每个格子到目标点的国王最少步数矩阵
    """
    tgt = np.asarray(target, dtype=np.int64).reshape(2,)
    validate_board_coords(tgt, board_size=board_size)

    rows, cols = np.meshgrid(np.arange(board_size), np.arange(board_size), indexing="ij")
    grid_coords = np.stack([rows, cols], axis=-1)  # 形状: (board_size, board_size, 2)
    return np.max(np.abs(grid_coords - tgt), axis=-1)


if __name__ == "__main__":
    np.random.seed(42)
    board_size = 8
    num_points = 10

    point_set = np.random.randint(0, board_size, size=(num_points, 2))
    target_point = np.random.randint(0, board_size, size=(2,))

    # 1. 逐点计算
    steps_loop = [chebyshev_distance(p, target_point) for p in point_set]

    # 2. 批量计算
    steps_batch = batch_king_steps(point_set, target_point, board_size=board_size)
    assert np.array_equal(np.array(steps_loop), steps_batch), "逐点与批量结果不一致"

    # 3. 与曼哈顿距离对比（国王对角步 vs 只能横纵走的步数）
    manhattan_steps = np.sum(np.abs(point_set - target_point.reshape(1, 2)), axis=1)

    # 4. 整张 8x8 棋盘步数分布图
    board_steps = build_king_distance_board(target_point, board_size=board_size)

    print(f"目标点坐标 (行, 列): {target_point.tolist()}")
    print("\n各随机点到目标点的 [国王步数(切比雪夫), 曼哈顿步数]:")
    for idx, (pt, c_step, m_step) in enumerate(zip(point_set, steps_batch, manhattan_steps), start=1):
        print(f"  点 {idx:2d} {pt.tolist()} -> 国王最少 {c_step} 步 | 曼哈顿距离 {m_step}")

    print(f"\n8x8 棋盘距离矩阵 (目标点处为 0):")
    print(board_steps)
