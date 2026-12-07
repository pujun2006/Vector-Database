import numpy as np
from scipy import sparse


def generate_sparse_vectors(
    vector_count: int,
    dimensions: int,
    density: float = 0.2,
    seed: int | None = 42,
) -> sparse.csr_matrix:
    """
    构造二维稀疏向量矩阵（CSR 格式），每行代表一个稀疏向量。
    :param vector_count: 向量数量（矩阵行数）
    :param dimensions: 向量维度（矩阵列数）
    :param density: 非零元素目标比例，范围 (0.0, 1.0]，例如 0.2 表示约 20% 元素非零
    :param seed: 随机种子
    :return: scipy.sparse.csr_matrix 稀疏矩阵
    """
    if vector_count <= 0 or dimensions <= 0:
        raise ValueError("vector_count 和 dimensions 必须为正整数")
    if not (0.0 < density <= 1.0):
        raise ValueError("density 必须在 (0.0, 1.0] 区间内")

    rng = np.random.default_rng(seed)
    values = rng.random((vector_count, dimensions), dtype=np.float64)
    mask = rng.random((vector_count, dimensions)) < density
    dense_with_zeros = np.where(mask, values, 0.0)

    # 转换为压缩稀疏行（CSR）格式，仅存储非零元素及其行列索引
    return sparse.csr_matrix(dense_with_zeros)


def analyze_sparsity(csr_mat: sparse.csr_matrix) -> dict:
    """
    对稀疏向量矩阵进行多维度稀疏性分析。
    :param csr_mat: CSR 稀疏矩阵
    :return: 包含非零数、非零密度、零值比例、逐行非零数及存储字节对比的字典
    """
    if not sparse.issparse(csr_mat):
        raise ValueError("输入必须是 SciPy 稀疏矩阵")

    csr = csr_mat.tocsr()
    rows, cols = csr.shape
    total_elements = rows * cols
    nnz = int(csr.nnz)

    density = nnz / total_elements if total_elements > 0 else 0.0
    zero_ratio = 1.0 - density

    # 统计每个稀疏向量的非零维度数量（indptr 相邻差值即每行非零元个数）
    per_row_nnz = np.diff(csr.indptr)
    per_row_density = per_row_nnz / cols if cols > 0 else np.zeros(rows)

    # 估算 CSR 存储占用（data + indices + indptr）与等价稠密数组占用
    csr_bytes = int(csr.data.nbytes + csr.indices.nbytes + csr.indptr.nbytes)
    dense_bytes = int(total_elements * np.dtype(csr.dtype).itemsize)

    return {
        "shape": (rows, cols),
        "total_elements": total_elements,
        "nnz": nnz,
        "density_nonzero_ratio": density,
        "zero_ratio": zero_ratio,
        "per_row_nnz": per_row_nnz.tolist(),
        "per_row_density": np.round(per_row_density, 4).tolist(),
        "csr_bytes": csr_bytes,
        "dense_bytes": dense_bytes,
    }


if __name__ == "__main__":
    VECTOR_COUNT = 5
    DIMENSIONS = 10
    TARGET_DENSITY = 0.2  # 目标非零元素比例 20%

    sparse_vectors = generate_sparse_vectors(
        vector_count=VECTOR_COUNT,
        dimensions=DIMENSIONS,
        density=TARGET_DENSITY,
        seed=42,
    )
    report = analyze_sparsity(sparse_vectors)

    print("稀疏矩阵（稠密视图展示）:\n", np.round(sparse_vectors.toarray(), 4))
    print("\n稀疏性分析报告:")
    print(f"  矩阵形状: {report['shape']}，总元素数: {report['total_elements']}")
    print(f"  实际非零元素数 (nnz): {report['nnz']}")
    print(f"  非零密度 (density): {report['density_nonzero_ratio']:.2%}（目标: {TARGET_DENSITY:.2%}）")
    print(f"  零值比例 (zero_ratio): {report['zero_ratio']:.2%}")
    print(f"  各向量非零维度数: {report['per_row_nnz']}")
    print(f"  各向量非零密度: {report['per_row_density']}")
    print(f"  存储占用对比: CSR={report['csr_bytes']} bytes vs 等价稠密={report['dense_bytes']} bytes")
