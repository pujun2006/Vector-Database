import heapq
import math
import numpy as np


class HNSWPathIndex:
    def __init__(self, m=4, ef_construction=16, ef_search=10, seed=42):
        self.m = m
        self.m_max0 = 2 * m
        self.ef_construction = ef_construction
        self.ef_search = ef_search
        self.ml = 1.0 / math.log(m) if m > 1 else 1.0
        self.rng = np.random.default_rng(seed)

        self.vectors = []          # 全局向量列表: node_id -> ndarray
        self.deleted = set()       # 已删除节点 ID 集合
        self.node_levels = {}      # node_id -> 该节点所在最高层
        self.layers = []           # layers[level][node_id] = set(neighbor_ids)
        self.entry_point = None
        self.max_layer = -1

    def _dist(self, v1, v2):
        return float(np.linalg.norm(v1 - v2))

    def _random_level(self):
        u = max(self.rng.random(), 1e-12)
        return int(-math.log(u) * self.ml)

    def _ensure_layers(self, target_layer):
        while len(self.layers) <= target_layer:
            self.layers.append({})

    def _is_active(self, node_id):
        return node_id not in self.deleted

    def _search_layer(self, query, entry_ids, ef, level, allow_deleted=True):
        """
        在指定层执行动态候选集搜索（Beam Search）
        建图/修路阶段 allow_deleted=True 可借助中转节点维持连通；
        最终查询输出时可过滤已删除节点。
        """
        valid_entries = [ep for ep in entry_ids if ep in self.layers[level]]
        if not valid_entries:
            return []

        visited = set(valid_entries)
        candidates = []  # 最小堆: (dist, node_id)
        results = []     # 最大堆（存 -dist）: (-dist, node_id)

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

            for nb in self.layers[level].get(curr_id, set()):
                if nb not in visited:
                    visited.add(nb)
                    d = self._dist(query, self.vectors[nb])
                    furthest_dist = -results[0][0]
                    if len(results) < ef or d < furthest_dist:
                        heapq.heappush(candidates, (d, nb))
                        heapq.heappush(results, (-d, nb))
                        if len(results) > ef:
                            heapq.heappop(results)

        ranked = sorted([(-neg_d, nid) for neg_d, nid in results], key=lambda x: x[0])
        if not allow_deleted:
            ranked = [(d, nid) for d, nid in ranked if self._is_active(nid)]
        return ranked

    def _select_neighbors_heuristic(self, center_id, candidates, max_m):
        """
        启发式多样性选边：避免同向冗余连接，提升图导航性
        """
        selected = []
        discarded = []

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
            for d_cand, cand_id in discarded:
                if all(nid != cand_id for _, nid in selected):
                    selected.append((d_cand, cand_id))
                    if len(selected) >= max_m:
                        break

        return [nid for _, nid in selected]

    def _trim_connections(self, node_id, level, max_conn):
        """
        裁剪 node_id 在 level 层的超限连边，并同步清理被剔除的反向边
        """
        neighbors = self.layers[level].get(node_id, set())
        if len(neighbors) <= max_conn:
            return

        node_vec = self.vectors[node_id]
        cands = [(self._dist(node_vec, self.vectors[nb]), nb) for nb in neighbors]
        kept = set(self._select_neighbors_heuristic(node_id, cands, max_conn))
        removed = neighbors - kept
        self.layers[level][node_id] = kept

        for rem_nb in removed:
            if node_id in self.layers[level].get(rem_nb, set()):
                self.layers[level][rem_nb].discard(node_id)

    def insert(self, vec):
        """
        增量插入向量并构建/更新分层搜索路径
        """
        node_id = len(self.vectors)
        self.vectors.append(vec)
        node_level = self._random_level()
        self.node_levels[node_id] = node_level
        self._ensure_layers(max(node_level, self.max_layer))

        for l in range(node_level + 1):
            self.layers[l][node_id] = set()

        if self.entry_point is None:
            self.entry_point = node_id
            self.max_layer = node_level
            return node_id

        curr_obj = self.entry_point
        curr_dist = self._dist(vec, self.vectors[curr_obj])

        # 1. 自顶向下贪心降维至 node_level + 1，定位切入点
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

        # 2. 从 min(node_level, max_layer) 向下到第 0 层建边并更新邻居连接
        for l in range(min(node_level, self.max_layer), -1, -1):
            max_conn = self.m_max0 if l == 0 else self.m
            candidates = self._search_layer(vec, entry_ids, self.ef_construction, l, allow_deleted=True)
            selected = self._select_neighbors_heuristic(node_id, candidates, self.m)

            self.layers[l][node_id].update(selected)
            for nb in selected:
                self.layers[l].setdefault(nb, set()).add(node_id)
                self._trim_connections(nb, l, max_conn)

            entry_ids = [nid for _, nid in candidates]

        # 3. 若出现更高层节点，更新全局最高层与入口点
        if node_level > self.max_layer:
            self.max_layer = node_level
            self.entry_point = node_id

        return node_id

    def delete_and_optimize(self, target_id):
        """
        删除节点并对受影响局部路径执行重连与多样化选边优化
        """
        if target_id < 0 or target_id >= len(self.vectors) or target_id in self.deleted:
            return

        self.deleted.add(target_id)
        top_l = self.node_levels.get(target_id, 0)

        for l in range(min(top_l, self.max_layer), -1, -1):
            layer_graph = self.layers[l]
            affected_neighbors = list(layer_graph.get(target_id, set()))
            max_conn = self.m_max0 if l == 0 else self.m

            # 移除指向 target_id 的边
            for nb in affected_neighbors:
                layer_graph.get(nb, set()).discard(target_id)

            # 对原邻居进行局部重连优化：让相邻节点互相补充连接并做启发式裁剪
            for nb in affected_neighbors:
                if nb not in layer_graph or not self._is_active(nb):
                    continue
                nb_vec = self.vectors[nb]
                # 收集 nb 当前邻居及“已删节点的其他邻居”作为重连候选
                relink_pool = set(layer_graph[nb])
                for other_nb in affected_neighbors:
                    if other_nb != nb and other_nb in layer_graph and self._is_active(other_nb):
                        relink_pool.add(other_nb)
                        relink_pool.update(
                            x for x in layer_graph.get(other_nb, set()) if self._is_active(x)
                        )

                cands = [(self._dist(nb_vec, self.vectors[x]), x) for x in relink_pool if x != nb]
                selected = self._select_neighbors_heuristic(nb, cands, max_conn)
                layer_graph[nb] = set(selected)
                for sel_id in selected:
                    layer_graph.setdefault(sel_id, set()).add(nb)
                    self._trim_connections(sel_id, l, max_conn)

            # 删除 target_id 在该层的邻接条目
            layer_graph.pop(target_id, None)

        # 若全局入口点被删除，从最高层重新挑选有效入口
        if self.entry_point == target_id:
            self.entry_point = None
            for l in range(self.max_layer, -1, -1):
                active_nodes = [nid for nid in self.layers[l].keys() if self._is_active(nid)]
                if active_nodes:
                    self.entry_point = active_nodes[0]
                    break

    def search(self, query, k=3, ef_search=None):
        """
        执行分层搜索并返回 Top-k 结果及逐层搜索路径
        """
        if self.entry_point is None:
            return [], {}

        ef = max(ef_search if ef_search is not None else self.ef_search, k)
        curr_obj = self.entry_point
        curr_dist = self._dist(query, self.vectors[curr_obj])
        trace = {}

        # 1. 高层贪心逐层下沉
        for l in range(self.max_layer, 0, -1):
            layer_path = [curr_obj]
            changed = True
            while changed:
                changed = False
                for nb in self.layers[l].get(curr_obj, set()):
                    d = self._dist(query, self.vectors[nb])
                    if d < curr_dist:
                        curr_dist = d
                        curr_obj = nb
                        layer_path.append(curr_obj)
                        changed = True
            trace[f"layer_{l}"] = layer_path

        # 2. 第 0 层束搜索
        raw_results = self._search_layer(query, [curr_obj], ef, level=0, allow_deleted=False)
        trace["layer_0_top_ef"] = [nid for _, nid in raw_results]
        return raw_results[:k], trace


if __name__ == "__main__":
    np.random.seed(42)
    vectors = np.random.rand(40, 2)
    query = np.array([0.5, 0.5])

    hnsw = HNSWPathIndex(m=4, ef_construction=16, ef_search=10, seed=42)
    for v in vectors:
        hnsw.insert(v)

    top_k, trace = hnsw.search(query, k=3)
    print("删除前分层搜索路径:", trace)
    print("删除前 Top-3:", [(idx, round(d, 6)) for d, idx in top_k])

    # 模拟删除当前第 1 近邻并执行局部重连优化
    if len(top_k) > 1:
        removed_id = top_k[1][1]
        hnsw.delete_and_optimize(removed_id)
        top_k_after, trace_after = hnsw.search(query, k=3)
        print(f"\n删除节点 {removed_id} 并重连优化后路径:", trace_after)
        print("优化后 Top-3:", [(idx, round(d, 6)) for d, idx in top_k_after])
