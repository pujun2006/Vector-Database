import numpy as np


class BallTreeNode:
    """BallTree 节点结构"""

    def __init__(self, center, radius, indices, left=None, right=None, is_leaf=False):
        self.center = center      # 包围球中心 (D,)
        self.radius = radius      # 包围球半径 (标量)
        self.indices = indices    # 叶子节点对应的原始数据索引；非叶子节点可为 None 或整体索引
        self.left = left          # 左子节点
        self.right = right        # 右子节点
        self.is_leaf = is_leaf    # 是否为叶子节点


class BallTree:
    """基于超球体划分与中位数投影切分的 BallTree"""

    def __init__(self, data, leaf_size=2):
        self.data = np.asarray(data, dtype=np.float64)
        if self.data.ndim != 2 or len(self.data) == 0:
            raise ValueError("data 必须是非空的二维数组 (N, D)")
        self.leaf_size = max(1, int(leaf_size))
        self.root = self._build_tree(np.arange(len(self.data), dtype=np.intp))

    def _compute_ball(self, pts):
        """计算点集的质心与最大包围半径"""
        center = np.mean(pts, axis=0)
        radius = float(np.max(np.linalg.norm(pts - center, axis=1)))
        return center, radius

    def _select_split_axis(self, pts):
        """
        近似寻找跨度最大的两个点 p1, p2，返回划分方向向量 (p2 - p1)
        """
        n = len(pts)
        # 1. 从第 0 个点出发找最远点 p1
        d0 = np.linalg.norm(pts - pts[0], axis=1)
        p1 = int(np.argmax(d0))

        # 2. 从 p1 出发找最远点 p2
        d1 = np.linalg.norm(pts - pts[p1], axis=1)
        p2 = int(np.argmax(d1))

        direction = pts[p2] - pts[p1]
        norm = np.linalg.norm(direction)
        if norm < 1e-12:
            # 所有点几乎重合时，退化为方差最大的维度
            variances = np.var(pts, axis=0)
            axis = int(np.argmax(variances))
            vec = np.zeros(pts.shape[1], dtype=np.float64)
            vec[axis] = 1.0
            return vec
        return direction / norm

    def _build_tree(self, indices):
        """递归构建 BallTree，indices 为原始数据索引数组"""
        pts = self.data[indices]
        center, radius = self._compute_ball(pts)

        # 达到叶子阈值或无法再有效细分时生成叶子节点
        if len(indices) <= self.leaf_size:
            return BallTreeNode(
                center=center,
                radius=radius,
                indices=indices,
                is_leaf=True,
            )

        direction = self._select_split_axis(pts)
        projections = pts @ direction
        median_val = np.median(projections)

        left_mask = projections <= median_val
        right_mask = ~left_mask

        left_indices = indices[left_mask]
        right_indices = indices[right_mask]

        # 防御性兜底：若中位数导致某一侧为空（如大量重复投影值），强制平分
        if len(left_indices) == 0 or len(right_indices) == 0:
            order = np.argsort(projections)
            mid = len(indices) // 2
            left_indices = indices[order[:mid]]
            right_indices = indices[order[mid:]]

        left_node = self._build_tree(left_indices)
        right_node = self._build_tree(right_indices)

        return BallTreeNode(
            center=center,
            radius=radius,
            indices=None,
            left=left_node,
            right=right_node,
            is_leaf=False,
        )

    def query_radius(self, query_point, r):
        """利用三角不等式剪枝，查询距离 query_point 不超过 r 的原始数据索引与距离"""
        q = np.asarray(query_point, dtype=np.float64)
        results = []

        def _dfs(node):
            if node is None:
                return
            dist_to_center = np.linalg.norm(q - node.center)
            # 若查询球与当前包围球完全不相交，直接剪枝
            if dist_to_center - node.radius > r:
                return

            if node.is_leaf:
                pts = self.data[node.indices]
                dists = np.linalg.norm(pts - q, axis=1)
                mask = dists <= r
                for idx, d in zip(node.indices[mask], dists[mask]):
                    results.append((int(idx), float(d)))
                return

            _dfs(node.left)
            _dfs(node.right)

        _dfs(self.root)
        results.sort(key=lambda x: x[1])
        return results

    def knn(self, query_point, k=1):
        """查询距离 query_point 最近的 k 个点，返回 [(原始索引, 距离), ...]"""
        q = np.asarray(query_point, dtype=np.float64)
        k = min(max(1, int(k)), len(self.data))
        best = []  # 维护 (dist, idx) 列表

        def _min_possible_dist(node):
            # 查询点到包围球表面的最小可能距离
            return max(0.0, float(np.linalg.norm(q - node.center)) - node.radius)

        def _dfs(node):
            nonlocal best
            if node is None:
                return

            current_kth = best[-1][0] if len(best) == k else np.inf
            if _min_possible_dist(node) > current_kth:
                return

            if node.is_leaf:
                pts = self.data[node.indices]
                dists = np.linalg.norm(pts - q, axis=1)
                for idx, d in zip(node.indices, dists):
                    best.append((float(d), int(idx)))
                best.sort(key=lambda x: x[0])
                best = best[:k]
                return

            # 优先搜索中心距离更近的子树，更快收紧剪枝上界
            d_left = np.linalg.norm(q - node.left.center) if node.left else np.inf
            d_right = np.linalg.norm(q - node.right.center) if node.right else np.inf
            if d_left <= d_right:
                _dfs(node.left)
                _dfs(node.right)
            else:
                _dfs(node.right)
                _dfs(node.left)

        _dfs(self.root)
        return [(idx, dist) for dist, idx in best]


def print_tree(node, depth=0, branch="Root"):
    if node is None:
        return
    indent = "  " * depth
    leaf_info = f", 叶子索引: {node.indices.tolist()}" if node.is_leaf else ""
    print(
        f"{indent}[{branch}] 中心: {np.round(node.center, 3)}, "
        f"半径: {node.radius:.3f}, 叶子: {node.is_leaf}{leaf_info}"
    )
    print_tree(node.left, depth + 1, "L")
    print_tree(node.right, depth + 1, "R")


if __name__ == "__main__":
    np.random.seed(42)
    data = np.random.rand(10, 3)

    tree = BallTree(data, leaf_size=2)
    print("BallTree 结构:")
    print_tree(tree.root)

    target = data[0]
    print("\n对 data[0] 做 3-NN 查询:")
    for idx, dist in tree.knn(target, k=3):
        print(f"  原始索引={idx}, 距离={dist:.4f}, 坐标={np.round(data[idx], 3)}")

    print("\n对 data[0] 做半径 r=0.5 范围查询:")
    for idx, dist in tree.query_radius(target, r=0.5):
        print(f"  原始索引={idx}, 距离={dist:.4f}")
