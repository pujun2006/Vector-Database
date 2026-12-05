import time
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors
import umap


def generate_clustered_dataset(
    num_samples: int = 1500,
    dimensions: int = 50,
    num_clusters: int = 6,
    cluster_spread: float = 0.8,
    center_scale: float = 6.0,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """
    生成带明确分簇结构的高维向量与真实簇标签，
    避免纯均匀噪声导致非线性降维缺乏可对照结构。
    """
    rng = np.random.default_rng(seed)
    centers = rng.normal(loc=0.0, scale=center_scale, size=(num_clusters, dimensions))
    labels = rng.integers(0, num_clusters, size=num_samples)
    noise = rng.normal(loc=0.0, scale=cluster_spread, size=(num_samples, dimensions))
    data = (centers[labels] + noise).astype(np.float32)
    return data, labels


def calc_knn_preservation(high_dim: np.ndarray, low_dim: np.ndarray, k: int = 15) -> float:
    """
    计算高维空间中每个样本的前 k 近邻在低维空间中的平均保留比例（排除自身）。
    """
    nn_high = NearestNeighbors(n_neighbors=k + 1, metric="euclidean").fit(high_dim)
    idx_high = nn_high.kneighbors(return_distance=False)[:, 1:]

    nn_low = NearestNeighbors(n_neighbors=k + 1, metric="euclidean").fit(low_dim)
    idx_low = nn_low.kneighbors(return_distance=False)[:, 1:]

    overlaps = [len(set(h) & set(l)) / k for h, l in zip(idx_high, idx_low)]
    return float(np.mean(overlaps))


def run_tsne_and_umap_comparison() -> None:
    train_data, train_labels = generate_clustered_dataset(
        num_samples=1500,
        dimensions=50,
        num_clusters=6,
        cluster_spread=0.8,
        center_scale=6.0,
        seed=42,
    )
    test_data, _ = generate_clustered_dataset(
        num_samples=200,
        dimensions=50,
        num_clusters=6,
        cluster_spread=0.8,
        center_scale=6.0,
        seed=2026,
    )

    # 1. t-SNE 降维（新版 scikit-learn 使用 max_iter；兼容旧版可做回退）
    t0 = time.perf_counter()
    try:
        tsne = TSNE(n_components=2, perplexity=30, max_iter=1000, random_state=42, init="pca")
    except TypeError:
        tsne = TSNE(n_components=2, perplexity=30, n_iter=1000, random_state=42, init="pca")
    tsne_emb = tsne.fit_transform(train_data)
    tsne_time = time.perf_counter() - t0

    # 2. UMAP 降维与新样本投影
    t0 = time.perf_counter()
    reducer = umap.UMAP(
        n_components=2,
        n_neighbors=15,
        min_dist=0.1,
        metric="euclidean",
        random_state=42,
    )
    umap_emb = reducer.fit_transform(train_data)
    umap_fit_time = time.perf_counter() - t0

    t0 = time.perf_counter()
    umap_test_emb = reducer.transform(test_data)
    umap_transform_time = time.perf_counter() - t0

    # 3. 对比参考基线：PCA 2D
    t0 = time.perf_counter()
    pca_emb = PCA(n_components=2, random_state=42).fit_transform(train_data)
    pca_time = time.perf_counter() - t0

    # 4. 计算定量对比指标
    tsne_knn = calc_knn_preservation(train_data, tsne_emb, k=15)
    umap_knn = calc_knn_preservation(train_data, umap_emb, k=15)
    pca_knn = calc_knn_preservation(train_data, pca_emb, k=15)

    tsne_sil = float(silhouette_score(tsne_emb, train_labels))
    umap_sil = float(silhouette_score(umap_emb, train_labels))
    pca_sil = float(silhouette_score(pca_emb, train_labels))

    print("=== t-SNE vs UMAP（附 PCA 2D 参考）定量对比 ===")
    print(f"{'指标':<24} | {'t-SNE':>12} | {'UMAP':>12} | {'PCA (2D)':>12}")
    print("-" * 70)
    print(f"{'拟合耗时 (ms)':<24} | {tsne_time * 1000:12.2f} | {umap_fit_time * 1000:12.2f} | {pca_time * 1000:12.2f}")
    print(f"{'15-NN 局部邻域保留率':<24} | {tsne_knn:12.4f} | {umap_knn:12.4f} | {pca_knn:12.4f}")
    print(f"{'低维簇轮廓系数 (Silhouette)':<24} | {tsne_sil:12.4f} | {umap_sil:12.4f} | {pca_sil:12.4f}")
    print(f"{'二维坐标标准差 (dim0, dim1)':<24} | {np.std(tsne_emb[:, 0]):5.2f},{np.std(tsne_emb[:, 1]):5.2f} | {np.std(umap_emb[:, 0]):5.2f},{np.std(umap_emb[:, 1]):5.2f} | {np.std(pca_emb[:, 0]):5.2f},{np.std(pca_emb[:, 1]):5.2f}")

    print(f"\nUMAP 新样本 transform 耗时 ({test_data.shape[0]} 条): {umap_transform_time * 1000:.2f} ms, 输出形状: {umap_test_emb.shape}")

    # 5. 超参数敏感度观察：UMAP 调整 (n_neighbors, min_dist)
    print("\n=== UMAP 超参数变化对局部邻域保留率与轮廓系数的影响 ===")
    for n_nb, m_dist in [(5, 0.05), (15, 0.1), (40, 0.5)]:
        m = umap.UMAP(n_components=2, n_neighbors=n_nb, min_dist=m_dist, random_state=42)
        emb = m.fit_transform(train_data)
        print(
            f"n_neighbors={n_nb:2d}, min_dist={m_dist:4.2f} -> "
            f"15-NN保留率: {calc_knn_preservation(train_data, emb, k=15):.4f}, "
            f"轮廓系数: {silhouette_score(emb, train_labels):.4f}"
        )


if __name__ == "__main__":
    run_tsne_and_umap_comparison()
