import time
import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import NearestNeighbors
import faiss


def generate_data(num_points=1000, dimensions=100, seed=42):
    """生成高维随机数据"""
    rng = np.random.default_rng(seed)
    return rng.random((num_points, dimensions))


def recall_at_k(exact_neighbors, approx_neighbors):
    """计算单个查询的 Recall@k（不含自身查询点时）"""
    exact_set = set(exact_neighbors)
    approx_set = set(approx_neighbors)
    return len(exact_set & approx_set) / len(exact_neighbors)


def main():
    num_points = 1000
    dimensions = 100
    reduced_dim = 10
    k = 5
    query_index = 0

    original_data = generate_data(num_points=num_points, dimensions=dimensions, seed=42)

    # 1. PCA 降维与方差解释率
    pca = PCA(n_components=reduced_dim, random_state=42)
    reduced_data = pca.fit_transform(original_data)
    explained_ratio = float(np.sum(pca.explained_variance_ratio_))

    # Faiss 需要 float32 连续数组
    reduced_f32 = np.ascontiguousarray(reduced_data, dtype=np.float32)
    query_f32 = reduced_f32[query_index : query_index + 1]

    print(f"原始数据形状: {original_data.shape}")
    print(f"降维后数据形状: {reduced_data.shape}")
    print(f"前 {reduced_dim} 个主成分累计方差解释率: {explained_ratio:.4f}")

    # 2. 精确欧氏最近邻基线（在降维后的 10 维空间中计算，注意排除自身）
    exact_nn = NearestNeighbors(n_neighbors=k + 1, metric="euclidean")
    t0 = time.perf_counter()
    exact_nn.fit(reduced_data)
    _, exact_indices_all = exact_nn.kneighbors(reduced_data[query_index].reshape(1, -1))
    exact_time_ms = (time.perf_counter() - t0) * 1000

    exact_neighbors = [int(idx) for idx in exact_indices_all[0] if int(idx) != query_index][:k]

    # 3. 使用 Faiss IndexHNSWFlat 替代 hnswlib（METRIC_L2 返回平方欧氏距离）
    faiss_hnsw = faiss.IndexHNSWFlat(reduced_dim, 16, faiss.METRIC_L2)
    faiss_hnsw.hnsw.efConstruction = 200
    faiss_hnsw.hnsw.efSearch = 50
    faiss_hnsw.add(reduced_f32)

    t1 = time.perf_counter()
    sq_distances, labels = faiss_hnsw.search(query_f32, k + 1)
    hnsw_time_ms = (time.perf_counter() - t1) * 1000

    hnsw_pairs = [
        (int(lbl), float(np.sqrt(max(dist, 0.0))))
        for lbl, dist in zip(labels[0], sq_distances[0])
        if int(lbl) != -1 and int(lbl) != query_index
    ][:k]
    hnsw_neighbors = [lbl for lbl, _ in hnsw_pairs]
    hnsw_eu_dists = [dist for _, dist in hnsw_pairs]

    r_at_k = recall_at_k(exact_neighbors, hnsw_neighbors)
    print("\n--- 欧氏距离（L2）检索对比（Faiss HNSW vs 精确近邻，排除自身） ---")
    print(f"精确近邻 Top-{k} 索引: {exact_neighbors} (耗时: {exact_time_ms:.3f} ms)")
    print(f"Faiss HNSW 近邻 Top-{k} 索引: {hnsw_neighbors} (耗时: {hnsw_time_ms:.3f} ms)")
    print(f"Faiss HNSW 对应欧氏距离: {[round(d, 4) for d in hnsw_eu_dists]}")
    print(f"Recall@{k}: {r_at_k:.4f}")

    # 4. 余弦相似度对比（统一排除自身索引 query_index）
    orig_sim = cosine_similarity(original_data[query_index].reshape(1, -1), original_data)[0]
    red_sim = cosine_similarity(reduced_data[query_index].reshape(1, -1), reduced_data)[0]

    orig_top_k = [int(i) for i in np.argsort(orig_sim)[::-1] if i != query_index][:k]
    red_top_k = [int(i) for i in np.argsort(red_sim)[::-1] if i != query_index][:k]

    print("\n--- 余弦相似度 Top-k 对比（排除自身） ---")
    print(f"降维前（100维）Top-{k} 索引: {orig_top_k}")
    print(f"降维后（{reduced_dim}维）Top-{k} 索引: {red_top_k}")
    print(f"降维前后 Top-{k} 交集重合度: {recall_at_k(orig_top_k, red_top_k):.4f}")


if __name__ == "__main__":
    main()
