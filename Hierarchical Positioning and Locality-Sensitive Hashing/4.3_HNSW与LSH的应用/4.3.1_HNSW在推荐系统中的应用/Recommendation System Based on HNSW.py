import heapq
import math
import time
import numpy as np


def generate_rec_data(
    num_items: int = 500,
    dimensions: int = 32,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """生成零均值内容向量与单个用户兴趣向量。"""
    rng = np.random.default_rng(seed)
    item_vectors = rng.standard_normal((num_items, dimensions))
    user_vector = rng.standard_normal(dimensions)
    return item_vectors, user_vector


def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    """计算两向量的余弦距离（1 - 余弦相似度），值越小越相似。"""
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a < 1e-12 or norm_b < 1e-12:
        return 1.0
    sim = float(np.dot(a, b) / (norm_a * norm_b))
    return max(0.0, min(2.0, 1.0 - sim))


class HNSWRecommenderIndex:
    """支持 Top-K 候选检索与余弦相似度排序的 HNSW 召回索引。"""

    def __init__(
        self,
        m: int = 8,
        ef_search: int = 32,
        seed: int = 42,
    ) -> None:
        self.m = m
        self.ef_search = ef_search
        self.rng = np.random.default_rng(seed)
        self.m_l = 1.0 / math.log(max(m, 2))

        self.vectors: np.ndarray | None = None
        self.entry_point: int | None = None
        self.max_layer: int = -1
        # node_levels[node_id] = 该节点出现的最高层号
        self.node_levels: list[int] = []
        # graphs[layer][node_id] = list[neighbor_id]
        self.graphs: list[dict[int, list[int]]] = []

    def _sample_level(self) -> int:
        """按指数衰减分布采样节点的最高层级。"""
        u = max(float(self.rng.random()), 1e-12)
        return int(-math.log(u) * self.m_l)

    def _ensure_layers(self, target_layer: int) -> None:
        while len(self.graphs) <= target_layer:
            self.graphs.append({})

    def _search_layer(
        self,
        query: np.ndarray,
        entry_id: int,
        ef: int,
        layer_id: int,
    ) -> list[tuple[float, int]]:
        """在指定层执行贪心 + 固定宽度候选队列搜索，返回升序 [(距离, 节点ID), ...]。"""
        graph = self.graphs[layer_id]
        assert self.vectors is not None

        visited: set[int] = {entry_id}
        d0 = cosine_distance(query, self.vectors[entry_id])
        # candidates 为最小堆：(dist, node_id)
        candidates: list[tuple[float, int]] = [(d0, entry_id)]
        # results 为最大堆（存负距离以便快速剔除最远点）：(-dist, node_id)
        results: list[tuple[float, int]] = [(-d0, entry_id)]

        while candidates:
            dist_c, curr_id = heapq.heappop(candidates)
            worst_dist = -results[0][0]
            if dist_c > worst_dist and len(results) >= ef:
                break

            for nb_id in graph.get(curr_id, ()):
                if nb_id in visited:
                    continue
                visited.add(nb_id)
                d_nb = cosine_distance(query, self.vectors[nb_id])
                worst_dist = -results[0][0]
                if len(results) < ef or d_nb < worst_dist:
                    heapq.heappush(candidates, (d_nb, nb_id))
                    heapq.heappush(results, (-d_nb, nb_id))
                    if len(results) > ef:
                        heapq.heappop(results)

        return sorted(((-neg_d, nid) for neg_d, nid in results), key=lambda x: x[0])

    def _connect_bidirectionally(self, src: int, dst: int, layer_id: int) -> None:
        """建立双向连边并裁剪超出最大度数限制的边。"""
        assert self.vectors is not None
        graph = self.graphs[layer_id]

        for u, v in ((src, dst), (dst, src)):
            nbrs = graph.setdefault(u, [])
            if v not in nbrs:
                nbrs.append(v)
            if len(nbrs) > self.m:
                u_vec = self.vectors[u]
                nbrs_sorted = sorted(nbrs, key=lambda nid: cosine_distance(u_vec, self.vectors[nid]))
                graph[u] = nbrs_sorted[: self.m]

    def build(self, vectors: np.ndarray) -> None:
        """增量构建分层小世界图索引。"""
        arr = np.asarray(vectors, dtype=np.float64)
        self.vectors = arr
        n_items = len(arr)
        self.node_levels = [0] * n_items
        self.graphs = []
        self.entry_point = None
        self.max_layer = -1

        for idx in range(n_items):
            level = self._sample_level()
            self.node_levels[idx] = level
            self._ensure_layers(level)
            for l_id in range(level + 1):
                self.graphs[l_id].setdefault(idx, [])

            if self.entry_point is None:
                self.entry_point = idx
                self.max_layer = level
                continue

            curr_entry = self.entry_point
            # 1. 从顶层贪心下沉到 level + 1 层
            for l_id in range(self.max_layer, level, -1):
                if curr_entry in self.graphs[l_id]:
                    nearest = self._search_layer(arr[idx], curr_entry, ef=1, layer_id=l_id)
                    curr_entry = nearest[0][1]

            # 2. 在 min(level, max_layer) 到 0 层搜索并建立双向连接
            upper = min(level, self.max_layer)
            for l_id in range(upper, -1, -1):
                if curr_entry not in self.graphs[l_id]:
                    # 若当前入口不在该层，退化为该层已有节点中距离最近者
                    layer_nodes = list(self.graphs[l_id].keys())
                    curr_entry = min(
                        layer_nodes,
                        key=lambda nid: cosine_distance(arr[idx], arr[nid]),
                    )
                found = self._search_layer(arr[idx], curr_entry, ef=self.m, layer_id=l_id)
                for _, nb_id in found[: self.m]:
                    if nb_id != idx:
                        self._connect_bidirectionally(idx, nb_id, l_id)
                if found:
                    curr_entry = found[0][1]

            if level > self.max_layer:
                self.max_layer = level
                self.entry_point = idx

    def search_top_k(
        self,
        query_vector: np.ndarray,
        top_k: int = 5,
        ef_search: int | None = None,
    ) -> list[tuple[int, float]]:
        """返回去重后的 Top-K [(内容索引, 余弦相似度), ...]，按相似度降序排列。"""
        if self.vectors is None or self.entry_point is None:
            raise RuntimeError("请先调用 build() 构建索引")

        q = np.asarray(query_vector, dtype=np.float64)
        ef = self.ef_search if ef_search is None else max(ef_search, top_k)
        curr_entry = self.entry_point

        for l_id in range(self.max_layer, 0, -1):
            if curr_entry in self.graphs[l_id]:
                nearest = self._search_layer(q, curr_entry, ef=1, layer_id=l_id)
                curr_entry = nearest[0][1]

        bottom_candidates = self._search_layer(q, curr_entry, ef=ef, layer_id=0)
        # 转为 (item_idx, cosine_similarity) 并取前 top_k
        ranked = [
            (nid, round(1.0 - dist, 6))
            for dist, nid in bottom_candidates[:top_k]
        ]
        return ranked


def recommend_items(
    user_vector: np.ndarray,
    index: HNSWRecommenderIndex,
    top_k: int = 5,
    ef_search: int = 32,
) -> list[tuple[int, float]]:
    """召回用户兴趣向量对应的 Top-K 相似内容。"""
    return index.search_top_k(user_vector, top_k=top_k, ef_search=ef_search)


if __name__ == "__main__":
    item_vectors, user_vector = generate_rec_data(num_items=500, dimensions=32, seed=42)
    index = HNSWRecommenderIndex(m=8, ef_search=32, seed=42)

    t0 = time.perf_counter()
    index.build(item_vectors)
    build_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    recs = recommend_items(user_vector, index, top_k=5, ef_search=32)
    query_ms = (time.perf_counter() - t1) * 1000.0

    # 与全量精确余弦相似度对比召回率
    norms_items = np.linalg.norm(item_vectors, axis=1)
    norm_user = np.linalg.norm(user_vector)
    exact_sims = (item_vectors @ user_vector) / np.maximum(norms_items * norm_user, 1e-12)
    exact_top5 = np.argsort(-exact_sims)[:5]
    exact_set = set(int(i) for i in exact_top5)
    ann_set = set(idx for idx, _ in recs)
    recall_at_5 = len(exact_set & ann_set) / 5.0

    print(f"构图耗时: {build_ms:.2f} ms | 查询耗时: {query_ms:.3f} ms | Recall@5: {recall_at_5:.2f}")
    print("HNSW 召回 Top-5 (内容索引, 余弦相似度):", recs)
    print("精确检索 Top-5 (内容索引, 余弦相似度):", [(int(i), round(float(exact_sims[i]), 6)) for i in exact_top5])
