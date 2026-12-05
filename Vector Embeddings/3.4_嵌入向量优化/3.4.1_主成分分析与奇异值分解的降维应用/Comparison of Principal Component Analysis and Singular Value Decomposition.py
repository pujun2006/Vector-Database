import time
import numpy as np
from scipy import sparse
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.metrics.pairwise import euclidean_distances


def generate_clustered_vectors(
    num_points: int = 1500,
    dimensions: int = 50,
    num_clusters: int = 5,
    mean_shift: float = 5.0,
    seed: int = 42,
) -> np.ndarray:
    """
    生成带聚类结构与明显非零均值偏移的高维向量数据，
    便于观察中心化（PCA）与未中心化奇异值分解（TruncatedSVD）的差异。
    """
    rng = np.random.default_rng(seed)
    centers = rng.normal(loc=mean_shift, scale=2.0, size=(num_clusters, dimensions))
    labels = rng.integers(0, num_clusters, size=num_points)
    noise = rng.normal(loc=0.0, scale=0.6, size=(num_points, dimensions))
    return (centers[labels] + noise).astype(np.float32)


def generate_sparse_matrix(
    num_rows: int = 1500,
    num_cols: int = 500,
    density: float = 0.03,
    seed: int = 42,
) -> sparse.csr_matrix:
    """生成模拟稀疏特征矩阵（如词袋/TF-IDF 风格稀疏矩阵）"""
    rng = np.random.default_rng(seed)
    mat = sparse.random(
        num_rows,
        num_cols,
        density=density,
        format="csr",
        random_state=rng,
        dtype=np.float32,
    )
    return mat


def calc_recall_at_k(pred_indices: np.ndarray, gt_indices: np.ndarray, top_k: int = 10) -> float:
    """计算多条查询的平均 Recall@K"""
    recalls = []
    for pred, gt in zip(pred_indices, gt_indices):
        recalls.append(len(set(pred[:top_k]) & set(gt[:top_k])) / top_k)
    return float(np.mean(recalls))


def evaluate_dense_comparison(data: np.ndarray, n_components: int = 10, top_k: int = 10) -> None:
    """在稠密带偏移数据上对比 PCA 与 TruncatedSVD 的方差、重构误差与检索召回"""
    pca = PCA(n_components=n_components)
    svd = TruncatedSVD(n_components=n_components, random_state=42)

    t0 = time.perf_counter()
    pca_reduced = pca.fit_transform(data)
    pca_time = time.perf_counter() - t0
    pca_recon = pca.inverse_transform(pca_reduced)
    pca_mse = float(np.mean((data - pca_recon) ** 2))

    t0 = time.perf_counter()
    svd_reduced = svd.fit_transform(data)
    svd_time = time.perf_counter() - t0
    svd_recon = svd.inverse_transform(svd_reduced)
    svd_mse = float(np.mean((data - svd_recon) ** 2))

    # 以原始高维空间的前 100 条样本作为查询，评估降维后 Top-K 召回率
    num_queries = min(100, data.shape[0])
    orig_dist = euclidean_distances(data[:num_queries], data)
    gt_idx = np.argsort(orig_dist, axis=1)[:, 1 : top_k + 1]  # 排除自身（索引0）

    pca_dist = euclidean_distances(pca_reduced[:num_queries], pca_reduced)
    pca_pred = np.argsort(pca_dist, axis=1)[:, 1 : top_k + 1]
    pca_recall = calc_recall_at_k(pca_pred, gt_idx, top_k=top_k)

    svd_dist = euclidean_distances(svd_reduced[:num_queries], svd_reduced)
    svd_pred = np.argsort(svd_dist, axis=1)[:, 1 : top_k + 1]
    svd_recall = calc_recall_at_k(svd_pred, gt_idx, top_k=top_k)

    print(f"=== 稠密数据对比（形状={data.shape}, 降维至={n_components}维）===")
    print(f"{'指标':<22} | {'PCA':>14} | {'TruncatedSVD':>14}")
    print("-" * 58)
    print(f"{'累计解释方差比':<22} | {np.sum(pca.explained_variance_ratio_):14.4f} | {np.sum(svd.explained_variance_ratio_):14.4f}")
    print(f"{'重构均方误差 (MSE)':<22} | {pca_mse:14.4f} | {svd_mse:14.4f}")
    print(f"{'降维后向量平均范数':<22} | {np.mean(np.linalg.norm(pca_reduced, axis=1)):14.4f} | {np.mean(np.linalg.norm(svd_reduced, axis=1)):14.4f}")
    print(f"{'Top-10 检索召回率':<22} | {pca_recall:14.4f} | {svd_recall:14.4f}")
    print(f"{'拟合+变换耗时 (ms)':<22} | {pca_time * 1000:14.2f} | {svd_time * 1000:14.2f}")


def evaluate_dimension_curve(data: np.ndarray, dims: list[int]) -> None:
    """对比不同目标维度 k 下的累计解释方差比与重构 MSE"""
    print(f"\n=== 多维度变化对比（目标维度={dims}）===")
    print(f"{'k':>4} | {'PCA方差比':>10} | {'PCA MSE':>10} | {'SVD方差比':>10} | {'SVD MSE':>10}")
    print("-" * 56)

    for k in dims:
        pca = PCA(n_components=k)
        svd = TruncatedSVD(n_components=k, random_state=42)

        pca_z = pca.fit_transform(data)
        pca_mse = float(np.mean((data - pca.inverse_transform(pca_z)) ** 2))

        svd_z = svd.fit_transform(data)
        svd_mse = float(np.mean((data - svd.inverse_transform(svd_z)) ** 2))

        print(
            f"{k:4d} | "
            f"{np.sum(pca.explained_variance_ratio_):10.4f} | "
            f"{pca_mse:10.4f} | "
            f"{np.sum(svd.explained_variance_ratio_):10.4f} | "
            f"{svd_mse:10.4f}"
        )


def evaluate_sparse_input(sparse_mat: sparse.csr_matrix, n_components: int = 20) -> None:
    """
    展示 TruncatedSVD 对稀疏矩阵的原生适配性，
    并说明 PCA 在稀疏输入上会先转换为稠密矩阵（不推荐直接用于超大稀疏矩阵）。
    """
    svd = TruncatedSVD(n_components=n_components, random_state=42)
    t0 = time.perf_counter()
    svd_reduced = svd.fit_transform(sparse_mat)
    svd_time = time.perf_counter() - t0

    # 对比：若强制用 PCA 处理稀疏矩阵，需先转为稠密数组（仅在小规模演示时使用）
    dense_copy = sparse_mat.toarray()
    pca = PCA(n_components=n_components)
    t0 = time.perf_counter()
    pca_reduced = pca.fit_transform(dense_copy)
    pca_time = time.perf_counter() - t0

    print(f"\n=== 稀疏输入对比（形状={sparse_mat.shape}, 非零率={sparse_mat.nnz / sparse_mat.size:.4f}, k={n_components}）===")
    print(f"TruncatedSVD（直接输入稀疏矩阵）耗时: {svd_time * 1000:.2f} ms, 输出形状: {svd_reduced.shape}, 累计方差比: {np.sum(svd.explained_variance_ratio_):.4f}")
    print(f"PCA（需先转稠密数组）          耗时: {pca_time * 1000:.2f} ms, 输出形状: {pca_reduced.shape}, 累计方差比: {np.sum(pca.explained_variance_ratio_):.4f}")


if __name__ == "__main__":
    dense_data = generate_clustered_vectors(
        num_points=1500,
        dimensions=50,
        num_clusters=5,
        mean_shift=5.0,
        seed=42,
    )
    evaluate_dense_comparison(dense_data, n_components=10, top_k=10)
    evaluate_dimension_curve(dense_data, dims=[2, 5, 10, 20, 30])

    sparse_data = generate_sparse_matrix(
        num_rows=1500,
        num_cols=500,
        density=0.03,
        seed=42,
    )
    evaluate_sparse_input(sparse_data, n_components=20)
