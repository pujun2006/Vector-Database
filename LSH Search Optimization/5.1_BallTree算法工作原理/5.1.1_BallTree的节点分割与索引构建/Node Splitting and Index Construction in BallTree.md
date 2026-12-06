Node Splitting and Index Construction in BallTree.py代码完整覆盖了 **BallTree 的三个核心阶段**：节点超球体建模、递归空间划分，以及基于三角不等式的剪枝检索。

### 1. 节点结构：`BallTreeNode`

每个节点代表数据空间中的一个超球体（Ball），保存了做空间索引和剪枝所需的最小关键信息：

* **`center` 与 `radius**`：由 `_compute_ball` 计算。`center` 是当前子集点云的算术质心，`radius` 是所有点到 `center` 的最大欧氏距离。只要查询点到 `center` 的距离减去 `radius` 大于当前阈值，整个超球体内部就不可能存在更近的点。
* **`indices` 与 `is_leaf**`：叶子节点（`is_leaf=True`）存储该球内实际包含的数据点在 `self.data` 中的行号索引，查询落到叶子时才逐点计算精确距离；内部节点（`is_leaf=False`）将 `indices` 设为 `None`，避免重复保存索引并明确区分中间节点与叶子节点。
* **`left` 与 `right**`：分别指向左、右子超球体节点，构成一棵二叉树。

---

### 2. 建树与划分：`BallTree.__init__` 与 `_build_tree`

建树过程从全体索引 `np.arange(len(self.data))` 出发自顶向下递归：

1. **输入校验与叶子终止**：
* 在 `__init__` 中将 `data` 转为二维浮点数组，检查非空与维度，并规范化 `leaf_size`（至少为 1）。
* 当当前子集点数小于或等于 `self.leaf_size` 时，直接返回叶子节点，停止继续划分。


2. **两步最远点确定划分轴（`_select_split_axis`）**：
* 先算所有点到 `pts[0]` 的距离并取最大值得到 `p1`，再算所有点到 `pts[p1]` 的距离并取最大值得到 `p2`。相比原版两两枚举的平方级复杂度，这一步只需两次线性扫描即可找到跨度较大的两个锚点。
* 单位化向量 `pts[p2] - pts[p1]` 作为主划分方向；若所有点重合导致范数接近 0，则退化为方差最大的坐标轴方向，防止除零或方向退化。


3. **投影中位数划分与空集兜底**：
* 计算 `projections = pts @ direction`，将高维点映射到一维方向上，再取中位数 `median_val` 生成 `left_mask` 和 `right_mask`。
* 若因大量点投影值相同导致某侧为空，则退化为按 `argsort(projections)` 从中间 `mid = len(indices) // 2` 强制平分，保证树高可控、不出现空子树。



---

### 3. 索引检索与剪枝：`query_radius` 与 `knn`

构建好索引后，查询通过深度优先搜索配合**包围球下界距离**跳过无关分支：

* **半径范围查询（`query_radius(query_point, r)`）**：
* 对每个节点先计算 `dist_to_center = np.linalg.norm(q - node.center)`。
* 根据三角不等式，球内任意点到 `q` 的距离至少为 `dist_to_center - node.radius`。若该值大于 `r`，说明整个球都在查询半径之外，直接 `return` 剪枝。
* 到达叶子节点后，只对这几个点计算真实距离并筛选 `dists <= r` 的结果，最后按距离升序排序。


* **K 近邻查询（`knn(query_point, k=1)`）**：
* 用 `_min_possible_dist(node)` 计算查询点到当前节点包围球表面的最小可能距离（不小于 `0.0`）。
* 当已集齐 `k` 个候选点时，`current_kth` 为当前第 `k` 近的距离；若 `_min_possible_dist(node) > current_kth`，则整棵子树不可能改善当前前 `k` 名，直接剪枝。
* 在访问左右子节点前，先比较 `q` 到左、右子球中心的距离，**优先进入更近的子树**，从而更快找到较近的点、尽早压低 `current_kth` 阈值，提升后续剪枝率。



---

### 4. 辅助打印与示例验证

* **`print_tree`**：按递归深度缩进打印 `[Root]`、`[L]`、`[R]` 分支的质心、半径、是否叶子及叶子索引，直观展示空间逐层细化的过程。
* **`__main__` 示例**：在固定随机种子生成的 10 个三维点上构建 `leaf_size=2` 的 BallTree，并分别演示 `knn` 与 `query_radius`，验证索引返回的原始行号与距离是否一致。
<img width="795" height="564" alt="25db5bdb-0650-4312-8a07-c0187925ef06" src="https://github.com/user-attachments/assets/28456424-316a-4d2e-b33d-8ef97e299143" />
