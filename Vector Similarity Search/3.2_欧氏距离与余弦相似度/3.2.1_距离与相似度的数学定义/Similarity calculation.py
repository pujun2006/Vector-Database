import numpy as np
from scipy.spatial.distance import cosine, euclidean


def calculate_euclidean_distance(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    a = np.asarray(vec_a, dtype=np.float64)
    b = np.asarray(vec_b, dtype=np.float64)
    return float(np.linalg.norm(a - b))


def calculate_cosine_similarity(
    vec_a: np.ndarray, vec_b: np.ndarray, eps: float = 1e-12
) -> float:
    a = np.asarray(vec_a, dtype=np.float64)
    b = np.asarray(vec_b, dtype=np.float64)
    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a <= eps or norm_b <= eps:
        return 0.0
    sim = float(np.dot(a, b)) / (norm_a * norm_b)
    return float(np.clip(sim, -1.0, 1.0))


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    vector_a = rng.random(3)
    vector_b = rng.random(3)

    print("向量 A:", vector_a)
    print("向量 B:", vector_b)
    print(f"欧氏距离（自定义）: {calculate_euclidean_distance(vector_a, vector_b):.6f}")
    print(f"欧氏距离（SciPy） : {euclidean(vector_a, vector_b):.6f}")
    print(f"余弦相似度（自定义）: {calculate_cosine_similarity(vector_a, vector_b):.6f}")
    print(f"余弦相似度（SciPy） : {1.0 - cosine(vector_a, vector_b):.6f}")
