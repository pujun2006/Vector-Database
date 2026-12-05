import time
import numpy as np
from sklearn.decomposition import PCA
from scipy.spatial.distance import cdist


def generate_clustered_vectors(num_clusters=10, points_per_cluster=100, dimensions=50):
    """生成带簇结构的合成向量，模拟具有局部语义邻域的嵌入空间"""
    rng = np.random.default_rng(42)
    centers = rng.normal(0, 3.0, size=(num_clusters, dimensions))
    vectors = []
    labels = []
    for c_idx, center in enumerate(centers):
        cluster_pts = center + rng.normal(0, 0.8, size=(points_per_cluster, dimensions))
        vectors.append(cluster_pts)
        labels.extend([c_idx] * points_per_cluster)
    data = np.vstack(vectors)
    # 归一化，更贴近常见余弦检索场景
    norms = np.linalg.norm(data, axis=1, keepdims=True) + 1e-12
    return data / norms, np.array(labels)


def recall_at_k(orig_data, red_data, queries_orig, queries_red, k=10):
    """计算降维后检索结果相对于原始高维空间的 Recall@K"""
    orig_dists = cdist(queries_orig, orig_data, metric="euclidean")
    red_dists = cdist(queries_red, red_data, metric="euclidean")

    recalls = []
    for i in range(len(queries_orig)):
        orig_top_k = set(np.argsort(orig_dists[i])[:k])
        red_top_k = set(np.argsort(red_dists[i])[:k])
        recalls.append(len(orig_top_k & red_top_k) / k)
    return float(np.mean(recalls))


if __name__ == "__main__":
    data, _ = generate_clustered_vectors(num_clusters=10, points_per_cluster=100, dimensions=50)

    rng = np.random.default_rng(123)
    # 从已有分布中采样查询向量并加入少量扰动，模拟真实查询
    sample_idx = rng.choice(len(data), size=50, replace=False)
    queries = data[sample_idx] + rng.normal(0, 0.15, size=(50, data.shape[1]))
    queries = queries / (np.linalg.norm(queries, axis=1, keepdims=True) + 1e-12)

    # PCA 降维（同时变换查询向量）
    pca = PCA(n_components=10, random_state=42)
    pca_data = pca.fit_transform(data)
    pca_queries = pca.transform(queries)

    # 局部距离相关性（仅评估每个点到其最近 20 个邻居的距离相关）
    orig_dist_mat = cdist(data, data, metric="euclidean")
    pca_dist_mat = cdist(pca_data, pca_data, metric="euclidean")
    nn_idx = np.argsort(orig_dist_mat, axis=1)[:, 1:21]
    local_corr = np.corrcoef(
        np.take_along_axis(orig_dist_mat, nn_idx, axis=1).flatten(),
        np.take_along_axis(pca_dist_mat, nn_idx, axis=1).flatten(),
    )[0, 1]

    # 检索 Recall@10 与单次批量检索耗时对比
    t0 = time.perf_counter()
    _ = cdist(queries, data, metric="euclidean")
    orig_ms = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    _ = cdist(pca_queries, pca_data, metric="euclidean")
    pca_ms = (time.perf_counter() - t0) * 1000

    r10 = recall_at_k(data, pca_data, queries, pca_queries, k=10)

    print(f"PCA (50 -> 10) 局部邻域距离相关系数: {local_corr:.4f}")
    print(f"PCA (50 -> 10) Top-10 Recall: {r10:.4f}")
    print(f"批量检索耗时: 原始 {orig_ms:.3f} ms vs PCA {pca_ms:.3f} ms")
