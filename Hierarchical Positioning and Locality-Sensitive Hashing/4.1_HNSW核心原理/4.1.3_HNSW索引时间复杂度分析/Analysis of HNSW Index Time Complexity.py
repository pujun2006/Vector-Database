import heapq
import math
import time
import numpy as np


def generate_vectors(num_vectors=2000, dimensions=16, seed=42):
    rng = np.random.default_rng(seed)
    return rng.random((num_vectors, dimensions), dtype=np.float32)


class HNSW:
    """
    可验证构建、查询与召回/延迟权衡的 HNSW 索引实现
    """

    def __init__(self, m=8, ef_construction=32, ef_search=20, seed=42):
        self.m = m
        self.m_max0 = 2 * m
        self.ef_construction = ef_construction
        self.ef_search = ef_search
        self.ml = 1.0 / math.log(m) if m > 1 else 1.0
        self.rng = np.random.default_rng(seed)

        self.vectors = []
        self.node_levels = []
        self.layers = []       # layers[level][node_id] = set(neighbor_ids)
        self.entry_point = None
        self.max_layer = -1

    def _dist(self, a, b):
        diff = a - b
        return float(np.dot(diff, diff))  # 使用平方欧氏距离，单调等价且省去开方

    def _random_level(self):
        u = max(self.rng.random(), 1e-12)
        return int(-math.log(u) * self.ml)

    def _ensure_layers(self, top_level):
        while len(self.layers) <= top_level:
            self.layers.append({})

    def _search_layer(self, query, entry_ids, ef, level):
        valid_entries = [ep for ep in entry_ids if ep in self.layers[level]]
        if not valid_entries:
            return []

        visited = set(valid_entries)
        candidates = []  # 最小堆: (dist_sq, node_id)
        results = []     # 最大堆（存 -dist_sq）: (-dist_sq, node_id)

        for ep in valid_entries:
            d = self._dist(query, self.vectors[ep])
            heapq.heappush(candidates, (d, ep))
            heapq.heappush(results, (-d, ep))
            if len(results) > ef:
                heapq.heappop(results)

        while candidates:
            curr_dist, curr_id = heapq.heappop(candidates)
            furthest_dist = -results[0][0]
            if curr_dist > furthest_dist and len(results) >= ef:
                break

            for nb in self.layers[level].get(curr_id, ()):
                if nb not in visited:
                    visited.add(nb)
                    d = self._dist(query, self.vectors[nb])
                    furthest_dist = -results[0][0]
                    if len(results) < ef or d < furthest_dist:
                        heapq.heappush(candidates, (d, nb))
                        heapq.heappush(results, (-d, nb))
                        if len(results) > ef:
                            heapq.heappop(results)

        return sorted([(-neg_d, nid) for neg_d, nid in results], key=lambda x: x[0])

    def _select_neighbors_heuristic(self, center_id, candidates, max_m):
        selected = []
        discarded = []
        center_vec = self.vectors[center_id]

        for d_center, cand_id in sorted(candidates, key=lambda x: x[0]):
            if cand_id == center_id:
                continue
            cand_vec = self.vectors[cand_id]
            occluded = any(
                self._dist(self.vectors[sel_id], cand_vec) < d_center
                for _, sel_id in selected
            )
            if not occluded:
                selected.append((d_center, cand_id))
                if len(selected) >= max_m:
                    break
            else:
                discarded.append((d_center, cand_id))

        if len(selected) < max_m:
            selected_ids = {nid for _, nid in selected}
            for d_cand, cand_id in discarded:
                if cand_id not in selected_ids:
                    selected.append((d_cand, cand_id))
                    selected_ids.add(cand_id)
                    if len(selected) >= max_m:
                        break

        return [nid for _, nid in selected]

    def _trim_connections(self, node_id, level, max_conn):
        neighbors = self.layers[level].get(node_id, set())
        if len(neighbors) <= max_conn:
            return
        node_vec = self.vectors[node_id]
        cands = [(self._dist(node_vec, self.vectors[nb]), nb) for nb in neighbors]
        kept = set(self._select_neighbors_heuristic(node_id, cands, max_conn))
        removed = neighbors - kept
        self.layers[level][node_id] = kept
        for rem_nb in removed:
            self.layers[level].get(rem_nb, set()).discard(node_id)

    def insert(self, vec):
        node_id = len(self.vectors)
        self.vectors.append(vec)
        level = self._random_level()
        self.node_levels.append(level)
        self._ensure_layers(max(level, self.max_layer))

        for l in range(level + 1):
            self.layers[l][node_id] = set()

        if self.entry_point is None:
            self.entry_point = node_id
            self.max_layer = level
            return node_id

        curr_obj = self.entry_point
        curr_dist = self._dist(vec, self.vectors[curr_obj])

        # 1. 高层贪心下沉至 level + 1
        for l in range(self.max_layer, level, -1):
            changed = True
            while changed:
                changed = False
                for nb in self.layers[l].get(curr_obj, ()):
                    d = self._dist(vec, self.vectors[nb])
                    if d < curr_dist:
                        curr_dist = d
                        curr_obj = nb
                        changed = True

        entry_ids = [curr_obj]

        # 2. 自 min(level, max_layer) 向下逐层建边
        for l in range(min(level, self.max_layer), -1, -1):
            max_conn = self.m_max0 if l == 0 else self.m
            candidates = self._search_layer(vec, entry_ids, self.ef_construction, l)
            selected = self._select_neighbors_heuristic(node_id, candidates, self.m)

            self.layers[l][node_id].update(selected)
            for nb in selected:
                self.layers[l].setdefault(nb, set()).add(node_id)
                self._trim_connections(nb, l, max_conn)

            entry_ids = [nid for _, nid in candidates]

        if level > self.max_layer:
            self.max_layer = level
            self.entry_point = node_id

        return node_id

    def build(self, vectors):
        for v in vectors:
            self.insert(v)

    def search(self, query, k=5, ef_search=None):
        if self.entry_point is None:
            return []

        ef = max(ef_search if ef_search is not None else self.ef_search, k)
        curr_obj = self.entry_point
        curr_dist = self._dist(query, self.vectors[curr_obj])

        for l in range(self.max_layer, 0, -1):
            changed = True
            while changed:
                changed = False
                for nb in self.layers[l].get(curr_obj, ()):
                    d = self._dist(query, self.vectors[nb])
                    if d < curr_dist:
                        curr_dist = d
                        curr_obj = nb
                        changed = True

        candidates = self._search_layer(query, [curr_obj], ef, level=0)
        return [(math.sqrt(d_sq), nid) for d_sq, nid in candidates[:k]]


def brute_force_knn(vectors, query, k=5):
    diffs = vectors - query
    dists = np.linalg.norm(diffs, axis=1)
    idx = np.argpartition(dists, min(k, len(dists) - 1))[:k]
    idx = idx[np.argsort(dists[idx])]
    return [(float(dists[i]), int(i)) for i in idx]


def evaluate_efficiency(num_vectors=2000, dimensions=16, num_queries=100, k=5):
    data = generate_vectors(num_vectors=num_vectors, dimensions=dimensions, seed=42)
    queries = generate_vectors(num_vectors=num_queries, dimensions=dimensions, seed=123)

    t0 = time.perf_counter()
    index = HNSW(m=8, ef_construction=32, ef_search=20, seed=42)
    index.build(data)
    build_time = time.perf_counter() - t0

    # 暴力检索基线
    t0 = time.perf_counter()
    gt_results = [brute_force_knn(data, q, k=k) for q in queries]
    bf_time = time.perf_counter() - t0

    print(f"数据规模: {num_vectors} 条 x {dimensions} 维 | 查询数: {num_queries} | Top-{k}")
    print(f"HNSW 建图耗时: {build_time * 1000:.2f} ms | 暴力检索总耗时: {bf_time * 1000:.2f} ms")
    print("-" * 65)

    for ef in [5, 10, 20, 50]:
        t0 = time.perf_counter()
        hnsw_results = [index.search(q, k=k, ef_search=ef) for q in queries]
        hnsw_time = time.perf_counter() - t0

        recalls = []
        for gt, pred in zip(gt_results, hnsw_results):
            gt_ids = {nid for _, nid in gt}
            pred_ids = {nid for _, nid in pred}
            recalls.append(len(gt_ids & pred_ids) / k)

        mean_recall = sum(recalls) / len(recalls)
        speedup = bf_time / hnsw_time if hnsw_time > 0 else float("inf")
        print(
            f"ef_search={ef:2d} | HNSW总耗时={hnsw_time * 1000:6.2f} ms "
            f"(单次 {hnsw_time / num_queries * 1000:5.3f} ms) | "
            f"加速比={speedup:5.2f}x | Recall@{k}={mean_recall * 100:6.2f}%"
        )


if __name__ == "__main__":
    evaluate_efficiency(num_vectors=2000, dimensions=16, num_queries=100, k=5)
