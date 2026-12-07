Recommendation Application Based on Jaccard Similarity.py代码实现了一个**基于用户协同过滤（UserCF）与杰卡德相似度的隐式反馈推荐原型**。整体流程涵盖二值交互矩阵构造、用户间杰卡德相似度矩阵计算、相似邻居筛选以及未交互物品的加权打分与 Top-K 推荐输出。

---

### 1. 整体架构与数据流

脚本由**三个业务函数**与一个 **`__main__` 执行入口**组成，数据流向如下：

1. **交互数据生成（`generate_user_item_matrix`）**：生成 `(user_count, item_count)` 的二维二值隐式交互矩阵，按目标零比例 `zero_ratio` 填充 `0`（未交互）与 `1`（已交互/喜欢）。
2. **用户相似度计算（`compute_jaccard_similarity_matrix`）**：两两计算用户交互集合的交并比 $J(u, v) = \frac{\vert{}I_u \cap I_v\vert{}}{\vert{}I_u \cup I_v\vert{}}$，构成对称的 `(user_count, user_count)` 相似度矩阵，并将对角线保持为 `0.0`。
3. **邻居加权打分与推荐（`generate_user_recommendations`）**：为每位用户挑选相似度最高的至多 `neighbor_k` 个正相关邻居，对尚未交互过的物品按邻居相似度加权求和，降序取前 `top_k` 个结果。
4. **运行与指标汇总（`__main__`）**：以 `5` 名用户、`8` 件物品、`zero_ratio=0.7` 运行示例，统计实际零元素比例并打印交互矩阵、相似度矩阵与推荐列表。

---

### 2. 核心函数逐一解析

#### `generate_user_item_matrix`

* **参数与边界检查**：校验 `user_count > 0`、`item_count > 0` 以及 `0.0 <= zero_ratio < 1.0`，非法输入立即抛出 `ValueError`。
* **隔离随机数生成**：使用 `np.random.default_rng(seed)` 生成独立的随机流，避免全局种子状态影响其他模块。
* **隐式二值矩阵构造**：通过 `rng.random((user_count, item_count)) >= zero_ratio` 生成布尔矩阵并转为 `np.int64`；当 `zero_ratio = 0.7` 时，约 `70%` 概率为 `0`，约 `30%` 概率为 `1`。

#### `compute_jaccard_similarity_matrix`

* **布尔化与形状检查**：将输入转为 `bool` 类型并验证为二维数组（`ndim == 2`），初始化全 `0.0` 的 `float64` 方阵。
* **上三角对称计算**：外层遍历 `i`，内层从 `i + 1` 遍历 `j`，利用 `mat[i] & mat[j]` 与 `mat[i] | mat[j]` 统计交集与并集元素数；若并集大于 `0` 则计算 `intersection / union`，否则记 `0.0`，并将结果同步写入 `(i, j)` 与 `(j, i)`。
* **自相似屏蔽**：对角线 `(i, i)` 不参与赋值，保持为 `0.0`，防止将用户自身当作相似邻居。

#### `generate_user_recommendations`

* **输入与参数校验**：检查 `interaction_matrix` 和 `similarity_matrix` 均为二维数组，`similarity_matrix` 形状需为 `(user_count, user_count)`，且 `top_k > 0`、`neighbor_k > 0`。
* **邻居筛选**：复制当前用户相似度行 `user_sim` 并把自身位置设为 `-1.0`，按降序排列后取前 `min(neighbor_k, user_count - 1)` 个索引，再过滤掉 `user_sim[v] <= 0.0` 的非正相关用户。
* **未交互物品加权排序**：仅遍历 `mat[u] == 0` 的未交互物品，计算 $\text{score}(u, \text{item}) = \sum_{v \in \text{TopNeighbors}(u)} J(u, v) \cdot r_{v, \text{item}}$，保留正得分候选并按得分降序截取 `top_k` 个 `(item_idx, score)` 二元组。

---

### 3. 运行结果
<img width="670" height="525" alt="4b70c803-9131-4ab4-b0a4-3dd13d165fc0" src="https://github.com/user-attachments/assets/08953383-d173-4abb-95e4-141aa4f68495" />

---
### 4. 工程细节与可拓展方向

| 维度 | 当前实现特点 | 规模化与工程改进方向 |
| --- | --- | --- |
| **相似度计算** | 嵌套循环计算两两集合交并比，适合小规模矩阵演示 | 用户量增大时，可改用稀疏矩阵乘法计算交集计数或采用 MinHash / 倒排索引加速 |
| **推荐得分机制** | 仅汇总 `selected_neighbors` 的相似度加权交互得分 | 可加入邻居相似度总和归一化、热门物品惩罚或物品侧协同过滤（ItemCF）融合 |
| **冷启动与空推荐** | 无正相关邻居或无候选正得分时返回空列表 | 实际业务中常补充热门榜或内容召回作为兜底策略 |
