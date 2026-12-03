import numpy as np
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors

# 模拟高维向量数据（100条5维向量）
np.random.seed(42)
data_vectors = np.random.rand(100, 5)
query_vector = np.array([0.5, 0.5, 0.5, 0.5, 0.5])


# ==========================================
# 1. 倒排索引（IVF 聚类分桶 + 选桶检索）
# ==========================================
class InvertedIndex:
    def __init__(self, n_clusters=10, random_state=42):
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.kmeans = None
        self.index = {}

    def build(self, vectors):
        """使用 K-Means 聚类划分空间，建立 质心桶 -> 向量ID列表 的倒排索引"""
        self.kmeans = KMeans(n_clusters=self.n_clusters, random_state=self.random_state, n_init=10)
        cluster_ids = self.kmeans.fit_predict(vectors)
        self.index = {i: [] for i in range(self.n_clusters)}
        for vec_id, bucket_id in enumerate(cluster_ids):
            self.index[int(bucket_id)].append(vec_id)

    def search(self, vectors, query_vec, top_k=3, nprobe=2):
        """先找最近的 nprobe 个聚类桶，再在桶内向量中计算欧氏距离并取 Top-K"""
        if self.kmeans is None:
            raise RuntimeError("请先调用 build() 构建倒排索引。")

        # 计算查询向量到各聚类中心的距离，选出最近的 nprobe 个桶
        centroid_dists = np.linalg.norm(self.kmeans.cluster_centers_ - query_vec, axis=1)
        probe_buckets = np.argsort(centroid_dists)[: max(1, min(nprobe, self.n_clusters))]

        candidate_ids = []
        for b_id in probe_buckets:
            candidate_ids.extend(self.index.get(int(b_id), []))

        if not candidate_ids:
            return [], probe_buckets.tolist()

        cand_dists = [np.linalg.norm(vectors[idx] - query_vec) for idx in candidate_ids]
        order = np.argsort(cand_dists)[:top_k]
        top_results = [(int(candidate_ids[i]), float(cand_dists[i])) for i in order]
        return top_results, [int(b) for b in probe_buckets]


inverted_index = InvertedIndex(n_clusters=10, random_state=42)
inverted_index.build(data_vectors)
ivf_results, probed = inverted_index.search(data_vectors, query_vector, top_k=3, nprobe=2)
print("【倒排索引 IVF】探查的桶ID:", probed)
print("【倒排索引 IVF】Top-3 (向量ID, 距离):", ivf_results)


# ==========================================
# 2. 图索引（构建 kNN 图 + 沿图边贪心搜索）
# ==========================================
class GraphIndex:
    def __init__(self, vectors):
        self.vectors = vectors
        self.graph = {}

    def build_graph(self, k=5):
        """使用 sklearn 构建有向 k 近邻图邻接表"""
        n_samples = len(self.vectors)
        n_neighbors = min(k + 1, n_samples)  # +1 是因为最近邻通常包含自身
        nbrs = NearestNeighbors(n_neighbors=n_neighbors, algorithm="auto").fit(self.vectors)
        _, indices = nbrs.kneighbors(self.vectors)

        self.graph = {}
        for i in range(n_samples):
            neighbors = [int(idx) for idx in indices[i] if int(idx) != i][:k]
            self.graph[i] = neighbors

    def _dist(self, idx_a, query_vec):
        return float(np.linalg.norm(self.vectors[idx_a] - query_vec))

    def search(self, query_vec, top_k=3, start_id=0, max_steps=50):
        """从起始节点出发，沿图的邻居边贪心逼近查询向量"""
        if not self.graph:
            raise RuntimeError("请先调用 build_graph() 构建图索引。")

        curr_id = start_id if start_id in self.graph else 0
        curr_dist = self._dist(curr_id, query_vec)
        visited = {curr_id}
        candidates = {curr_id: curr_dist}

        steps = 0
        while steps < max_steps:
            steps += 1
            best_next_id = None
            best_next_dist = curr_dist

            for nb_id in self.graph.get(curr_id, []):
                if nb_id not in visited:
                    visited.add(nb_id)
                    d = self._dist(nb_id, query_vec)
                    candidates[nb_id] = d
                    if d < best_next_dist:
                        best_next_dist = d
                        best_next_id = nb_id

            if best_next_id is not None:
                curr_id = best_next_id
                curr_dist = best_next_dist
            else:
                # 局部无更近邻居时，从已访问候选集中挑一个尚未扩展邻居的更优节点继续探索
                unexpanded = [
                    cid for cid, _ in sorted(candidates.items(), key=lambda x: x[1])
                    if any(nb not in visited for nb in self.graph.get(cid, []))
                ]
                if not unexpanded:
                    break
                curr_id = unexpanded[0]
                curr_dist = candidates[curr_id]

        sorted_candidates = sorted(candidates.items(), key=lambda x: x[1])[:top_k]
        return [(int(idx), float(d)) for idx, d in sorted_candidates], len(visited)


graph_index = GraphIndex(data_vectors)
graph_index.build_graph(k=5)
graph_results, visited_count = graph_index.search(query_vector, top_k=3, start_id=0)
print("\n【图索引】访问节点数:", visited_count, "/", len(data_vectors))
print("【图索引】Top-3 (向量ID, 距离):", graph_results)


# ==========================================
# 3. 分区技术（按规则切分数据并在目标分区内检索）
# ==========================================
class Partitioning:
    def __init__(self, vectors, num_partitions=10):
        if num_partitions <= 0:
            raise ValueError("num_partitions 必须为正整数。")
        self.vectors = vectors
        self.num_partitions = num_partitions
        self.partitions = {i: [] for i in range(num_partitions)}

    def assign_to_partitions(self):
        """按第 0 维区间划分分区（边界值 >= 1.0 归入最后一个分区，避免越界）"""
        self.partitions = {i: [] for i in range(self.num_partitions)}
        for idx, vec in enumerate(self.vectors):
            raw_id = int(vec[0] * self.num_partitions)
            part_id = max(0, min(raw_id, self.num_partitions - 1))
            self.partitions[part_id].append(idx)

    def search_in_partition(self, partition_id, query_vec, top_k=3):
        """仅在指定分区内计算欧氏距离并返回 Top-K"""
        ids = self.partitions.get(partition_id, [])
        if not ids:
            return []

        dists = [np.linalg.norm(self.vectors[i] - query_vec) for i in ids]
        order = np.argsort(dists)[:top_k]
        return [(int(ids[i]), float(dists[i])) for i in order]


partitioning = Partitioning(data_vectors, num_partitions=10)
partitioning.assign_to_partitions()
target_partition = int(max(0, min(query_vector[0] * 10, 9)))
part_results = partitioning.search_in_partition(target_partition, query_vector, top_k=3)
print(f"\n【分区检索】目标分区 {target_partition} 的 Top-3 (向量ID, 距离):", part_results)
