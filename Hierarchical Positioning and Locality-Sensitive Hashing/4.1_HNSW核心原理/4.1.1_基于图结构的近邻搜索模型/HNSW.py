import heapq
import math
import numpy as np


class HNSW:
    def __init__(self, m=4, ef_construction=16, ef_search=10, seed=42):
        """
        :param m: 每层最大连边数（非 0 层上限为 m，第 0 层上限为 2 * m）
        :param ef_construction: 建图阶段的动态候选集宽度
        :param ef_search: 查询阶段的动态候选集宽度
        :param seed: 随机种子
        """
        self.m = m
        self.m_max0 = 2 * m
        self.ef_construction = ef_construction
        self.ef_search = ef_search
        self.ml = 1.0 / math.log(m) if m > 1 else 1.0
        self.rng = np.random.default_rng(seed)

        self.vectors = []          # 存储向量: index -> ndarray
        self.entry_point = None    # 全局入口节点 ID
        self.max_layer = -1        # 当前最高层编号
        # layers[level][node_id] = set(neighbor_ids)
        self.layers = []

    def _dist(self, v1, v2):
        return float(np.linalg.norm(v1 - v2))

    def _random_level(self):
        # 指数衰减分配节点所在最高层
        u = max(self.rng.random(), 1e-12)
        return int(-math.log(u) * self.ml)

    def _ensure_layers(self, target_layer):
        while len(self.layers) <= target_layer:
            self.layers.append({})

    def _search_layer(self, query, entry_ids, ef, level):
        """
        在指定层级执行基于动态候选集的贪心/束搜索
        返回按距离升序排列的 [(dist, node_id), ...]
        """
        visited = set(entry_ids)
        # candidates: 最小堆，保存待扩展的 (dist, node_id)
        candidates = []
        # results: 最大堆（存 -dist），保存当前最优的 ef 个 ( -dist, node_id )
        results = []

        for ep in entry_ids:
            d = self._dist(query, self.vectors[ep])
            heapq.heappush(candidates, (d, ep))
            heapq.heappush(results, (-d, ep))
            if len(results) > ef:
                heapq.heappop(results)

        while candidates:
            curr_dist, curr_id = heapq.heappop(candidates)
            furthest_dist = -results[0][0]
            # 若当前最可能扩展的候选点已比结果集最差距离更远，可提前终止
            if curr_dist > furthest_dist and len(results) >= ef:
                break

            neighbors = self.layers[level].get(curr_id, set())
            for nb in neighbors:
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
        """
        启发式选边：优先保留近邻，并剔除被已有更近邻居“遮挡/同向冗余”的候选边
        candidates: [(dist_to_center, cand_id), ...]
        """
        selected = []
        discarded = []
        center_vec = self.vectors[center_id]

        for d_center, cand_id in sorted(candidates, key=lambda x: x[0]):
            if cand_id == center_id:
                continue
            cand_vec = self.vectors[cand_id]
            # 若已选邻居中存在某点 s，使得 s 到 cand 的距离小于 cand 到 center 的距离，
            # 说明 cand 在方向上与已有邻居高度重合，倾向跳过
            is_occluded = False
            for _, sel_id in selected:
                if self._dist(self.vectors[sel_id], cand_vec) < d_center:
                    is_occluded = True
                    break

            if not is_occluded:
                selected.append((d_center, cand_id))
                if len(selected) >= max_m:
                    break
            else:
                discarded.append((d_center, cand_id))

        # 若启发式筛选后不足 max_m 条，用丢弃的最近候选补足
        if len(selected) < max_m:
            for d_cand, cand_id in discarded:
                if all(nid != cand_id for _, nid in selected):
                    selected.append((d_cand, cand_id))
                    if len(selected) >= max_m:
                        break

        return [nid for _, nid in selected]

    def insert(self, vec):
        node_id = len(self.vectors)
        self.vectors.append(vec)
        node_level = self._random_level()
        self._ensure_layers(max(node_level, self.max_layer))

        for l in range(node_level + 1):
            self.layers[l][node_id] = set()

        # 首个节点直接成为全局入口
        if self.entry_point is None:
            self.entry_point = node_id
            self.max_layer = node_level
            return node_id

        curr_obj = self.entry_point
        curr_dist = self._dist(vec, self.vectors[curr_obj])

        # 1. 从顶层自顶向下贪心降维到 node_level + 1
        for l in range(self.max_layer, node_level, -1):
            changed = True
            while changed:
                changed = False
                for nb in self.layers[l].get(curr_obj, set()):
                    d = self._dist(vec, self.vectors[nb])
                    if d < curr_dist:
                        curr_dist = d
                        curr_obj = nb
                        changed = True

        entry_ids = [curr_obj]

        # 2. 从 min(node_level, max_layer) 向下到第 0 层建边
        for l in range(min(node_level, self.max_layer), -1, -1):
            max_conn = self.m_max0 if l == 0 else self.m
            candidates = self._search_layer(vec, entry_ids, self.ef_construction, l)
            selected_neighbors = self._select_neighbors_heuristic(node_id, candidates, self.m)

            # 添加双向边
            self.layers[l][node_id].update(selected_neighbors)
            for nb in selected_neighbors:
                self.layers[l].setdefault(nb, set()).add(node_id)
                # 若邻居连边超过上限，执行启发式裁剪
                if len(self.layers[l][nb]) > max_conn:
                    nb_vec = self.vectors[nb]
                    nb_cands = [(self._dist(nb_vec, self.vectors[x]), x) for x in self.layers[l][nb]]
                    trimmed = self._select_neighbors_heuristic(nb, nb_cands, max_conn)
                    self.layers[l][nb] = set(trimmed)
                    # 同步清理单向残留边
                    trimmed_set = set(trimmed)
                    for x in list(nb_cands):
                        cand_x = x[1]
                        if cand_x not in trimmed_set and nb in self.layers[l].get(cand_x, set()):
                            self.layers[l][cand_x].discard(nb)

            entry_ids = [nid for _, nid in candidates]

        if node_level > self.max_layer:
            self.max_layer = node_level
            self.entry_point = node_id

        return node_id

    def search(self, query, k=1, ef_search=None):
        if self.entry_point is None:
            return []
        ef = ef_search if ef_search is not None else self.ef_search
        ef = max(ef, k)

        curr_obj = self.entry_point
        curr_dist = self._dist(query, self.vectors[curr_obj])

        # 1. 高层贪心逐层下沉
        for l in range(self.max_layer, 0, -1):
            changed = True
            while changed:
                changed = False
                for nb in self.layers[l].get(curr_obj, set()):
                    d = self._dist(query, self.vectors[nb])
                    if d < curr_dist:
                        curr_dist = d
                        curr_obj = nb
                        changed = True

        # 2. 第 0 层束搜索（Beam Search）
        candidates = self._search_layer(query, [curr_obj], ef, level=0)
        return candidates[:k]


if __name__ == "__main__":
    np.random.seed(42)
    data_vectors = np.random.rand(50, 2)

    index = HNSW(m=4, ef_construction=16, ef_search=10, seed=42)
    for vec in data_vectors:
        index.insert(vec)

    query_vector = np.array([0.5, 0.5])
    top_k = index.search(query_vector, k=3)

    print(f"最高层: {index.max_layer}, 全局入口节点: {index.entry_point}")
    for rank, (dist, idx) in enumerate(top_k, start=1):
        print(f"Top-{rank}: 节点 {idx}, 距离: {dist:.6f}, 坐标: {data_vectors[idx]}")
