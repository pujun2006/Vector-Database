Ball Tree Query Process and Complexity Analysis.py代码实现了一个完整的**带剪枝统计与基准对比的 BallTree（球树）**，涵盖节点定义、空间划分建树、优先分支 $k$-NN 检索以及与暴力全量扫描的性能对比。

---

### 1. 节点结构：`BallTreeNode`

* **核心属性**：
* `points`、`indices`：保存当前节点管辖的数据点子集及其在原始 `data` 中的行索引。
* `center`、`radius`：当前子集的包围球质心与最大包围半径，用于构建空间下界。
* `left`、`right`：左、右子球节点指针。


* **`is_leaf` 属性**：通过 `self.left is None and self.right is None` 判断是否为叶子节点，避免额外维护易出错的状态标志。

---

### 2. 建树与划分：`BallTree.__init__`、`_build_tree` 与 `_split_points`

* **初始化与统计字典**：将输入规范化为二维 `float64` 数组，设定最小叶子阈值 `leaf_size`（至少为 1），初始化 `self.stats` 用于记录查询过程中的 `visited_nodes`（访问节点数）、`pruned_nodes`（剪枝跳过数）与 `leaf_dist_evals`（叶子内点距离计算次数）。
* **两步最远点 + 投影中位数切分（`_split_points`）**：
1. 先计算各点到 `points[0]` 的距离并取最大值得到 `p1`，再计算各点到 `points[p1]` 的距离并取最大值得到 `p2`，以较低开销近似点集直径方向。
2. 将点集沿单位化向量 `axis_vec / norm` 做内积投影，按中位数 `np.median(projections)` 划分为左右掩码 `left_mask` 与 `right_mask`。
3. 当向量范数过小（点几乎重合）或中位数切分导致某一侧为空时，回退为按投影排序后从中间 `mid = len(indices) // 2` 平分，保证树结构平衡且不产生空节点。



---

### 3. 优先分支剪枝查询：`query` 与 `_search`

* **距离下界剪枝**：在 `_search(node)` 中计算查询点 `q` 到包围球中心的距离 `center_dist`，得到球内点到 `q` 的最小可能距离：

<img width="605" height="44" alt="73791121-654c-41a4-b0ac-d080db4cfeee" src="https://github.com/user-attachments/assets/d4c99402-3978-47b0-9335-6a3896a24818" />




当已集齐 `k` 个候选点且 `lower_bound > best[-1][0]` 时，说明该包围球内不可能存在比当前第 `k` 近更近的点，计入 `pruned_nodes` 并直接返回。
* **叶子精算与 Top-$k$ 维护**：到达叶子节点后批量计算 `np.linalg.norm(node.points - q, axis=1)`，累加 `leaf_dist_evals`，并将更近的 `(距离, 原始索引)` 维护进升序列表 `best`（长度不超过 `k`）。
* **近球优先遍历**：在非叶子节点比较 `d_left` 与 `d_right`，先递归质心更近的子节点，有助于更快收紧 `best[-1][0]` 上界，从而提升另一侧子树的剪枝比例。

---

### 4. 基线对比与运行验证：`brute_force_knn` 与 `__main__`

* **`brute_force_knn`**：直接计算 `q` 到全部 `N` 个样本的欧氏距离并取前 `k` 小，作为精确性与计算量的对照基线。
* **主流程输出**：在 `N=2000, D=3, k=5, leaf_size=16` 的随机三维点集上测试建树耗时、查询耗时、节点访问/剪枝/距离计算次数，并核对 `tree_res` 与 `bf_res` 是否一致，直观展示空间剪枝省下的距离计算量。
<img width="1070" height="138" alt="55e6b1d2-6287-435c-9741-904d9f246d86" src="https://github.com/user-attachments/assets/8fd97782-9e77-4a53-a1ab-38fac47a1494" />
