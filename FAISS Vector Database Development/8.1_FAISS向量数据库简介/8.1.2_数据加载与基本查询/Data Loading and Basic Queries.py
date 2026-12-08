from pathlib import Path
import numpy as np
import faiss


def ensure_f32_contiguous(array: np.ndarray, expected_dim: int, name: str) -> np.ndarray:
    """校验二维形状并转换为 C 连续的 float32 数组。"""
    if array.ndim != 2 or array.shape[1] != expected_dim:
        raise ValueError(f"{name} 形状非法: 期望 (N, {expected_dim})，实际 {array.shape}")
    if array.shape[0] == 0:
        raise ValueError(f"{name} 样本数量不能为 0")
    return np.ascontiguousarray(array, dtype=np.float32)


def load_or_generate_vectors(
    num_vectors: int = 10000,
    num_queries: int = 5,
    dimension: int = 128,
    seed: int = 123,
    vectors_path: str | None = None,
    queries_path: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """从 .npy 文件加载向量；若未指定路径，则生成可复现的随机 float32 向量。"""
    if vectors_path is not None:
        raw_data = np.load(vectors_path)
        data = ensure_f32_contiguous(raw_data, dimension, "向量库 data")
    else:
        rng = np.random.default_rng(seed)
        data = rng.random((num_vectors, dimension), dtype=np.float32)

    if queries_path is not None:
        raw_queries = np.load(queries_path)
        query_vectors = ensure_f32_contiguous(raw_queries, dimension, "查询向量 query_vectors")
    else:
        rng = np.random.default_rng(seed + 1)
        query_vectors = rng.random((num_queries, dimension), dtype=np.float32)

    return data, query_vectors


def print_search_results(distances: np.ndarray, indices: np.ndarray, title: str) -> None:
    """格式化打印批量 Top-K 检索结果。"""
    print(f"\n--- {title} ---")
    for i, (dists, inds) in enumerate(zip(distances, indices)):
        print(f"查询向量 {i + 1}:")
        print(f"  最近邻索引 (ID): {inds}")
        print(f"  L2 距离平方:    {dists}")


def main() -> None:
    dimension = 128
    k = 5
    index_file = Path("example_index.faiss")

    # 1. 加载或生成向量数据（支持传入 .npy 文件路径进行真实数据加载）
    print("1. 准备向量库与查询向量...")
    data, query_vectors = load_or_generate_vectors(
        num_vectors=10000,
        num_queries=5,
        dimension=dimension,
        seed=123,
        vectors_path=None,  # 示例：可改为 "vectors.npy"
        queries_path=None,  # 示例：可改为 "queries.npy"
    )
    print(f"向量库形状: {data.shape}, dtype: {data.dtype}")
    print(f"查询向量形状: {query_vectors.shape}, dtype: {query_vectors.dtype}")

    # 2. 创建索引并加载向量到索引中
    print("\n2. 创建 IndexFlatL2 索引并入库...")
    index = faiss.IndexFlatL2(dimension)
    print(f"索引是否已训练 (is_trained): {index.is_trained}")

    index.add(data)
    print(f"入库后索引向量总数 (ntotal): {index.ntotal}")

    if index.ntotal < k:
        raise ValueError(f"索引向量数 ({index.ntotal}) 小于请求的 k ({k})")

    # 3. 执行基础 Top-K 检索
    print("\n3. 执行相似向量检索...")
    distances, indices = index.search(query_vectors, k)
    print_search_results(distances, indices, "原始内存索引检索结果")

    # 4. 持久化保存与重新加载校验
    print("\n4. 保存并重新加载索引...")
    faiss.write_index(index, str(index_file))
    print(f"索引已写入: {index_file.resolve()}")

    loaded_index = faiss.read_index(str(index_file))
    print(f"加载后索引向量总数 (ntotal): {loaded_index.ntotal}")

    loaded_distances, loaded_indices = loaded_index.search(query_vectors, k)
    print_search_results(loaded_distances, loaded_indices, "磁盘加载索引检索结果")

    indices_match = np.array_equal(indices, loaded_indices)
    distances_match = np.allclose(distances, loaded_distances, atol=1e-6)
    print(f"\n最近邻索引是否完全一致: {indices_match}")
    print(f"L2 距离平方是否数值一致: {distances_match}")


if __name__ == "__main__":
    main()
