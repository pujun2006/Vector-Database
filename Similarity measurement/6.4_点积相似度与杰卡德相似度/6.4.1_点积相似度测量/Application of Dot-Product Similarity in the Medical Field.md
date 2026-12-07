Application of Dot-Product Similarity in the Medical Field.py代码使用 NumPy 构建了一个**面向患者与治疗方案匹配的向量点积打分与 Top-K 推荐原型**。它涵盖特征向量生成、点积矩阵批量计算、禁忌/不适用项过滤以及候选排序输出，并对比了“保留特征量级与方案权重信号的原始点积”与“归一化后的余弦相似度”。

---

### 1. 整体架构与执行流程

整个脚本按**数据准备 -> 批量打分 -> 约束过滤与排序 -> 对比输出**四步推进：

1. **特征生成（`generate_patient_treatment_data`）**：生成 `(patient_count, dimensions)` 的患者向量矩阵和 `(treatment_count, dimensions)` 的治疗方案向量矩阵，支持通过 `normalize` 控制是否按行做 $L_2$ 归一化；未归一化时对部分方案乘以缩放系数，模拟高针对强度或高权重方案。
2. **矩阵内积打分（`calculate_patient_treatment_scores`）**：通过矩阵乘法 `p_mat @ t_mat.T` 计算所有患者与所有方案的点积，输出 `(patient_count, treatment_count)` 得分矩阵。
3. **禁忌过滤与 Top-K 提取（`generate_treatment_recommendations`）**：应用布尔掩码 `contraindication_mask` 屏蔽不适用方案，按得分降序取前 `top_k` 个候选方案。
4. **实验对比（`__main__`）**：分别运行未归一化的原始点积打分（带禁忌屏蔽）和 $L_2$ 归一化后的点积打分（等价于余弦相似度），直观对比模长权重对排序结果的影响。

---

### 2. 核心函数逐一解析

#### `generate_patient_treatment_data`

* **输入合法性检查**：要求 `patient_count`、`treatment_count`、`dimensions` 均为正整数，否则抛出 `ValueError`。
* **隔离随机生成器**：使用 `np.random.default_rng(seed)` 生成独立的随机数流，避免全局随机种子污染。
* **归一化与权重缩放分支**：
* `normalize=True`：按行计算 $L_2$ 范数，并通过 `np.divide(..., where=p_norms > 1e-12)` 做除零保护（范数极小时输出 `0`）。此时向量单位化，点积数值严格等于余弦相似度。
* `normalize=False`：取前 `max(1, treatment_count // 4)` 个方案乘以 `severity_or_weight_scale`（默认 `1.5`），使点积同时体现**特征维度对齐程度**与**方案/特征模长权重**。



#### `calculate_patient_treatment_scores`

* **二维与维度对齐校验**：将输入统一转为 `np.float64` 二维数组，校验 `ndim == 2` 且特征维度 `shape[1]` 相等。
* **批量点积计算**：执行 `p_mat @ t_mat.T`，第 `(i, j)` 个元素对应第 `i` 位患者与第 `j` 个治疗方案的点积 $\mathbf{p}_i \cdot \mathbf{t}_j = \sum_{k=1}^{d} p_{i,k} t_{j,k}$。

#### `generate_treatment_recommendations`

* **参数与掩码校验**：检查 `scores` 为二维数组、`top_k > 0`；若传入 `contraindication_mask`，则校验其形状与 `scores` 完全一致。
* **硬约束屏蔽**：复制 `scores` 后将 `contraindication_mask` 为 `True` 的位置设为 `-np.inf`，使禁忌方案在排序中排在末尾、不会被选入 Top-K。
* **Top-K 排序与类型转换**：`k = min(top_k, working_scores.shape[1])` 防止越界；用 `np.argsort(patient_scores)[-k:][::-1]` 取得分最高的 `k` 个索引并按降序排列，最后转换为原生 Python `int` 与 `float` 返回字典。

---

### 3. 运行结果
<img width="934" height="400" alt="aa3ff504-66c9-498d-8132-c76e98d996c5" src="https://github.com/user-attachments/assets/e987ed19-5ab4-4bd6-aa2c-ab0c85ab5151" />

---
### 4. 工程细节与医疗场景说明

| 维度 | 代码实现特点 | 实际落地时的补充考量 |
| --- | --- | --- |
| **相似度语义** | 支持切换原始点积（含模长/权重）与归一化点积（纯方向余弦） | 实际特征若存在量纲差异，需先做标准化或领域权重校准 |
| **安全与合规约束** | 通过 `contraindication_mask` 演示屏蔽不适用方案 | 真实医疗辅助系统需叠加严格临床指南、禁忌症/过敏规则与医生审核，不可仅凭向量打分决策 |
| **扩展性** | 矩阵乘法适合中小规模精确计算 | 方案库与患者队列扩大后，可结合分块计算或向量检索索引加速 |
