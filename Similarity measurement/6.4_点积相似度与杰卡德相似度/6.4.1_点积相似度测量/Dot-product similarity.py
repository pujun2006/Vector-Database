import numpy as np


def generate_vectors(size: int, dimensions: int, normalize: bool = False, seed: int | None = None) -> np.ndarray:
    """
    生成随机向量集合，可选是否进行 L2 归一化。
    :param size: 向量数量
    :param dimensions: 向量维度
    :param normalize: 是否进行 L2 归一化（归一化后点积等价于余弦相似度）
    :param seed: 随机种子；若传入独立种子可避免两个集合完全相同
    :return: 形状为 (size, dimensions) 的浮点向量数组
    """
    if size <= 0 or dimensions <= 0:
        raise ValueError("size 和 dimensions 必须为正整数")

    rng = np.random.default_rng(seed)
    vectors = rng.random((size, dimensions), dtype=np.float64)

    if normalize:
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        # 防止除零：范数为 0 时保持原向量（全 0）
        vectors = np.divide(vectors, norms, out=np.zeros_like(vectors), where=norms > 1e-12)

    return vectors


def compute_dot_product_similarity(vector_1: np.ndarray, vector_2: np.ndarray) -> float:
    """
    计算两个一维向量的点积相似度: sum(v1_i * v2_i)
    """
    v1 = np.asarray(vector_1, dtype=np.float64)
    v2 = np.asarray(vector_2, dtype=np.float64)

    if v1.ndim != 1 or v2.ndim != 1:
        raise ValueError("compute_dot_product_similarity 仅接受一维向量")
    if v1.shape != v2.shape:
        raise ValueError(f"向量维度不匹配: {v1.shape} vs {v2.shape}")

    return float(np.dot(v1, v2))


def compute_dot_product_matrix(set_1: np.ndarray, set_2: np.ndarray) -> np.ndarray:
    """
    计算两个二维向量集合 (N, D) 与 (M, D) 之间的两两点积矩阵，结果为 (N, M)。
    矩阵第 (i, j) 个元素表示 set_1[i] 与 set_2[j] 的点积。
    """
    s1 = np.asarray(set_1, dtype=np.float64)
    s2 = np.asarray(set_2, dtype=np.float64)

    if s1.ndim != 2 or s2.ndim != 2:
        raise ValueError("向量集合必须是二维数组 (num_vectors, dimensions)")
    if s1.shape[1] != s2.shape[1]:
        raise ValueError(f"特征维度不一致: {s1.shape[1]} vs {s2.shape[1]}")

    return s1 @ s2.T


if __name__ == "__main__":
    # 1. 生成两个独立且未归一化的向量集合（真正体现点积受“方向 + 模长”共同影响）
    raw_set_1 = generate_vectors(size=5, dimensions=4, normalize=False, seed=42)
    raw_set_2 = generate_vectors(size=5, dimensions=4, normalize=False, seed=100)

    raw_dot_matrix = compute_dot_product_matrix(raw_set_1, raw_set_2)

    # 验证单向量点积函数与矩阵元素的一致性
    pair_dot = compute_dot_product_similarity(raw_set_1[0], raw_set_2[0])
    assert np.isclose(pair_dot, raw_dot_matrix[0, 0]), "单向量点积与矩阵对应元素不一致"

    # 2. 生成对应的 L2 归一化向量集合（此时点积数值严格等于余弦相似度）
    norm_set_1 = generate_vectors(size=5, dimensions=4, normalize=True, seed=42)
    norm_set_2 = generate_vectors(size=5, dimensions=4, normalize=True, seed=100)

    norm_dot_matrix = compute_dot_product_matrix(norm_set_1, norm_set_2)

    print("未归一化向量集合1:\n", np.round(raw_set_1, 4))
    print("\n未归一化向量集合2:\n", np.round(raw_set_2, 4))
    print("\n原始点积相似度矩阵（受夹角与向量模长共同影响）:\n", np.round(raw_dot_matrix, 4))
    print("\nL2归一化后的点积矩阵（数值等价于余弦相似度，范围 [-1, 1]）:\n", np.round(norm_dot_matrix, 4))
    print(f"\n单对向量 raw_set_1[0] · raw_set_2[0] = {pair_dot:.4f}")
