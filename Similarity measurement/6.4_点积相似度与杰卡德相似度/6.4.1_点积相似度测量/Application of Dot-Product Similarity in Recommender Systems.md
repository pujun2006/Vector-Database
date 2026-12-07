Application of Dot-Product Similarity in Recommender Systems.py代码实现了一个**基于点积相似度的向量化推荐召回与排序原型**，包含特征生成、点积得分矩阵计算、历史交互过滤以及 Top-K 推荐列表生成四个阶段，并对比了“保留模长/热度信号的原始点积”与“归一化后的余弦相似度”。

---

### 1. 整体流程与架构

整个脚本采用模块化设计，数据沿以下链路流转：

1. **特征生成（`generate_user_item_data`）**：生成 `(user_count, dimensions)` 的用户向量矩阵和 `(item_count, dimensions)` 的物品向量矩阵；支持通过 `normalize` 切换是否做 $L_2$ 归一化，未归一化时按 `popularity_scale` 放大头部物品模长。
2. **批量打分（`calculate_user_item_scores`）**：执行矩阵乘法 `u_mat @ i_mat.T`，一次算完所有用户对所有物品的点积得分矩阵 `(user_count, item_count)`。
3. **过滤与排序（`generate_recommendations`）**：应用 `seen_mask` 屏蔽已交互物品，对每位用户的得分降序排序并截取前 `top_k` 个候选。
4. **实验对比（`__main__`）**：分别运行原始点积与 $L_2$ 归一化点积两组实验，打印 Top-3 推荐结果以观察模长加权对排序的影响。

---

### 2. 核心函数逐一解析

#### `generate_user_item_data`

* **输入校验**：要求 `user_count`、`item_count`、`dimensions` 均为正整数，不合法时立即抛出 `ValueError`。
* **随机源隔离**：使用 `np.random.default_rng(seed)` 生成独立的随机数流，避免全局随机种子状态污染。
* **模长与归一化控制**：
* `normalize=True`：按行计算 $L_2$ 范数，并用 `np.divide(..., where=norms > 1e-12)` 避免除零（零向量保持为 0）。此时向量单位化，点积数值等价于余弦相似度。
* `normalize=False`：取前 `max(1, item_count // 5)` 个物品作为热门候选，乘以 `popularity_scale`（如 `1.6`），让点积同时体现**兴趣方向对齐**与**物品模长权重**。



#### `calculate_user_item_scores`

* **形状与维度对齐**：将输入转为 `np.float64` 二维数组，校验 `ndim == 2` 且特征维度 `shape[1]` 相同。
* **向量化内积**：通过 `u_mat @ i_mat.T` 计算 $\text{score}(u, i) = \mathbf{u} \cdot \mathbf{v}_i$，避免双重 Python 循环，贴合向量召回与矩阵乘法计算模式。

#### `generate_recommendations`

* **参数与掩码校验**：检查 `scores` 为二维数组、`top_k > 0`，并在 `seen_mask` 存在时校验其形状与 `scores` 一致。
* **已交互屏蔽**：复制 `scores` 后将 `seen_mask` 对应位置设为 `-np.inf`，确保已曝光或已交互物品不会出现在推荐结果中（除非所有候选都被屏蔽）。
* **Top-K 提取与类型转换**：`k = min(top_k, working_scores.shape[1])` 防止 `top_k` 越界；`np.argsort(user_scores)[-k:][::-1]` 取出最高分索引并按降序排列，最后转为原生 Python `int` 与 `float` 组装字典。

---

### 3. 运行结果
<img width="761" height="356" alt="26d09d08-5c5d-495c-a45e-afe79b24ad0a" src="https://github.com/user-attachments/assets/32c6763e-162e-4be3-b2d1-4c3d2117a99f" />

---
### 4. 关键设计点与可拓展方向

| 模块/维度 | 当前实现亮点 | 可进一步拓展的方向 |
| --- | --- | --- |
| **打分语义** | 同时支持保留模长的原始点积与单位化余弦点积 | 加入用户活跃度模长、物品偏置项或温度系数控制热度倾斜程度 |
| **候选过滤** | 支持布尔掩码 `seen_mask` 屏蔽历史交互 | 扩展支持类目打散、业务黑名单或冷启动保底规则 |
| **检索规模** | 适合中小规模全量矩阵乘法精确打分 | 物品库扩大后可接入近似最近邻/最大内积检索（MIPS）索引或分块计算 |
| **评估闭环** | 输出结构清晰，便于对比排序变化 | 接入离线指标（如 Recall@K、NDCG@K、覆盖率）量化模长缩放收益 |
