import time
import numpy as np


class BallTreeNode:
    """BallTree 节点结构"""

    def __init__(self, points, indices, center, radius, left=None, right=None):
        self.points = points          # 当前节点包含的数据点 (N_sub, D)
        self.indices = indices        # 对应的原始数据索引 (N_sub,)
        self.center = center          # 包围球质心 (D,)
        self.radius = radius          # 包围球最大半径
        self.left = left              # 左子节点
        self.right = right            # 右子节点

    @property
    def is_leaf(self):
        return self.left is None and self.right is None


class BallTree:
    """支持优先分支剪枝检索与统计分析的 BallTree"""

    def __init__(self, data, leaf_size=2):
        self.data = np.asarray(data, dtype=np.float64)
        self.leaf_size = max(1, int(leaf_size))
        self.stats = {
            "visited_nodes": 0,
            "pruned_nodes": 0,
            "leaf_dist_evals": 0,
        }
        self.root = self._build_tree(self.data, np.arange(len(self.data), dtype=np.intp))

    def _make_node(self, points, indices, left=None, right=None):
        center = np.mean(points, axis=0)
        radius = float(np.max(np.linalg.norm(points - center, axis=1)))
        return BallTreeNode(points, indices, center, radius, left=left, right=right)

    def _split_points(self, points, indices):
        """
        两步最远点 + 投影中位数划分：
        1) 从首点找最远点 p1，再从 p1 找最远点 p2（近似直径方向）
        2) 沿 (p2 - p1) 投影并按中位数切分，保证平衡且避免空侧
        """
        d0 = np.linalg.norm(points - points[0], axis=1)
        p1 = int(np.argmax(d0))

        d1 = np.linalg.norm(points - points[p1], axis=1)
        p2 = int(np.argmax(d1))

        axis_vec = points[p2] - points[p1]
        norm = np.linalg.norm(axis_vec)
        if norm < 1e-12:
            # 退化情况：按索引平分
            mid = len(indices) // 2
            return indices[:mid], indices[mid:]

        projections = points @ (axis_vec / norm)
        median_val = np.median(projections)
        left_mask = projections <= median_val
        right_mask = ~left_mask

        left_idx = indices[left_mask]
        right_idx = indices[right_mask]

        if len(left_idx) == 0 or len(right_idx) == 0:
            order = np.argsort(projections)
            mid = len(indices) // 2
            left_idx = indices[order[:mid]]
            right_idx = indices[order[mid:]]

        return left_idx, right_idx

    def _build_tree(self, points, indices):
        if len(points) <= self.leaf_size:
            return self._make_node(points, indices)

        left_idx, right_idx = self._split_points(points, indices)
        left_node = self._build_tree(self.data[left_idx], left_idx)
        right_node = self._build_tree(self.data[right_idx], right_idx)
        return self._make_node(points, indices, left=left_node, right=right_node)

    def _reset_stats(self):
        self.stats = {
            "visited_nodes": 0,
            "pruned_nodes": 0,
            "leaf_dist_evals": 0,
        }

    def query(self, query_point, k=1):
        """
        查询距离 query_point 最近的 k 个点
        返回: [(距离, 原始索引), ...]
        """
        q = np.asarray(query_point, dtype=np.float64)
        k = min(max(1, int(k)), len(self.data))
        self._reset_stats()
        best = []  # 维护升序排列的 [(distance, index), ...]

        def _search(node):
            if node is None:
                return

            self.stats["visited_nodes"] += 1
            center_dist = float(np.linalg.norm(q - node.center))
            lower_bound = max(0.0, center_dist - node.radius)

            # 三角不等式剪枝：包围球内最近可能距离已超过当前第 k 近距离
            if len(best) == k and lower_bound > best[-1][0]:
                self.stats["pruned_nodes"] += 1
                return

            if node.is_leaf:
                dists = np.linalg.norm(node.points - q, axis=1)
                self.stats["leaf_dist_evals"] += len(node.points)
                for dist, idx in zip(dists, node.indices):
                    d_val = float(dist)
                    idx_val = int(idx)
                    if len(best) < k:
                        best.append((d_val, idx_val))
                        best.sort(key=lambda x: x[0])
                    elif d_val < best[-1][0]:
                        best[-1] = (d_val, idx_val)
                        best.sort(key=lambda x: x[0])
                return

            # 优先搜索质心更近的子节点，更快收紧剪枝上界
            d_left = float(np.linalg.norm(q - node.left.center)) if node.left else np.inf
            d_right = float(np.linalg.norm(q - node.right.center)) if node.right else np.inf
            if d_left <= d_right:
                _search(node.left)
                _search(node.right)
            else:
                _search(node.right)
                _search(node.left)

        _search(self.root)
        return best


def brute_force_knn(data, query_point, k=1):
    """暴力全量扫描基线，用于对比距离计算量与结果一致性"""
    q = np.asarray(query_point, dtype=np.float64)
    dists = np.linalg.norm(data - q, axis=1)
    order = np.argsort(dists)[:k]
    return [(float(dists[i]), int(i)) for i in order]


if __name__ == "__main__":
    np.random.seed(42)
    n_samples, n_dims, k = 2000, 3, 5
    data = np.random.rand(n_samples, n_dims)
    query_point = np.array([0.5, 0.5, 0.5])

    t0 = time.perf_counter()
    tree = BallTree(data, leaf_size=16)
    build_ms = (time.perf_counter() - t0) * 1000

    t1 = time.perf_counter()
    tree_res = tree.query(query_point, k=k)
    query_ms = (time.perf_counter() - t1) * 1000

    bf_res = brute_force_knn(data, query_point, k=k)

    print(f"数据规模: N={n_samples}, D={n_dims}, k={k}, leaf_size=16")
    print(f"建树耗时: {build_ms:.3f} ms | 查询耗时: {query_ms:.3f} ms")
    print(
        f"节点访问数: {tree.stats['visited_nodes']}, "
        f"剪枝跳过数: {tree.stats['pruned_nodes']}, "
        f"叶子点距离计算数: {tree.stats['leaf_dist_evals']} / {n_samples} (暴力基线)"
    )
    print("Top-k 结果 (距离, 索引):", [(round(d, 5), idx) for d, idx in tree_res])
    print("与暴力检索一致:", [(round(d, 8), idx) for d, idx in tree_res] == [(round(d, 8), idx) for d, idx in bf_res])
