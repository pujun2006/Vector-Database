Methods for Calculating Precision, Recall, and F1 Score.py代码实现了一个完整的**向量搜索 Top-$K$ 检索与评估实验框架**，涵盖数据生成、相似度检索（支持模拟 ANN 近似误差）、多条 Query 评估（宏平均与微平均的 Precision@K、Recall@K、F1@K）以及排序首命中指标 **MRR@K**。

---

## 一、 核心模块拆解

### 1. 数据与真值生成：`generate_vector_search_data`

该函数负责构建模拟向量库、查询向量与每条 Query 的真实相关集合（Ground Truth）：

* **L2 归一化与内积等价性**：对随机正态分布生成的 `db`（形状 `(num_db, dim)`）与 `queries`（形状 `(num_queries, dim)`）按行做 L2 归一化（`np.linalg.norm(..., axis=1, keepdims=True)`），并用 `1e-12` 防止除零。归一化后矩阵乘法 `q_norm @ db_norm.T` 的结果即为余弦相似度。
* **真值集合（`ground_truth`）构造**：以 `sim_matrix[i] >= rel_threshold` 筛选每条查询的相关向量索引，存为 `list[set[int]]`。在实际业务中，这一步通常替换为人工标注相关文档或历史点击/转化日志。

---

### 2. Top-$K$ 检索模拟：`retrieve_top_k`

该函数模拟向量检索引擎返回前 $K$ 个最相似向量的索引列表：

* **ANN 误差模拟**：计算基础相似度分数 `scores = query_vectors @ db_vectors.T` 后，当 `noisy_ann_ratio > 0.0` 时叠加正态扰动 `rng.normal(0.0, noisy_ann_ratio * 0.1, ...)`，模拟近似最近邻（ANN）索引因量化或图/倒排剪枝产生的分数偏差；设为 `0.0` 时退化为精确 Top-$K$ 检索。
* **高效 Top-$K$ 排序**：先用 `np.argpartition(-scores, kth=..., axis=1)[:, :top_k]` 在 $O(N)$ 平均时间复杂度内选出前 $K$ 个候选索引（不保证内部有序），再取出对应分数并用 `np.argsort(-part_scores, axis=1)` 在长度为 $K$ 的小数组内严格降序排列。

---

### 3. 多维度指标评估：`evaluate_topk_metrics`

该函数逐条遍历 `(pred_list, gt_set)`，截取前 $k$ 个预测结果 `pred_k = pred_list[:k]`（注意若去重或不足 $k$ 条，实际候选数以 `len(pred_k)` 为准）：

* **单条 Query 集合指标**：
* `tp = len(pred_set & gt_set)`、`fp = len(pred_set - gt_set)`、`fn = len(gt_set - pred_set)`
* `p_i = tp / len(pred_k)`（无返回时为 `0.0`）
* `r_i = tp / len(gt_set)`（无相关真值时为 `0.0`）
* `f1_i` 为 `p_i` 与 `r_i` 的调和平均（分母为 `0` 时置 `0.0`）


* **排序敏感补充指标（`MRR@K`）**：记录 `pred_k` 中第一个命中的相关向量位置 `rank_idx`（从 `1` 开始），贡献 `1.0 / rank_idx`，未命中则为 `0.0`；最后取所有查询均值。
* **宏平均 vs. 微平均**：
* **宏平均（`Macro_*@k`）**：直接对每条查询的 `p_i`、`r_i`、`f1_i` 求均值，每条查询权重相等。
* **微平均（`Micro_*@k`）**：将每条查询在全库 `num_db` 上的 `0/1` 真值向量与预测向量拼接后，调用 `sklearn.metrics` 的 `precision_score`、`recall_score`、`f1_score`（设置 `zero_division=0` 避免除零警告），相当于跨所有查询汇总全局 `TP`、`FP`、`FN` 后再计算指标。



---

## 二、 主程序与关键参数细节

在 `__main__` 入口中，设置了 `num_db = 1000`、`num_queries = 50`、`dim = 128`、`k = 10` 与 `noisy_ann_ratio = 0.3`：

* **阈值与维度匹配**：128 维随机正态向量的余弦相似度普遍集中在 `0` 附近，极少达到 `0.72`，因此主程序将 `rel_threshold` 设为 `0.25` 以保证能筛出一定数量的相关真值。若换用预训练文本/图像 Embedding，需根据真实相似度分布重新校准 `rel_threshold` 或改用标注真值。
* **潜在改进点**：
1. `evaluate_topk_metrics` 构造 `y_true` 和 `y_pred` 时，每个查询都会生成长度为 `num_db`（如 `1000`）的数组，50 条查询拼接后长度为 `50000`；当 `num_db` 和 `num_queries` 很大时，直接用累加的全局 `tp_sum`、`fp_sum`、`fn_sum` 计算微平均会更省内存。
2. `retrieve_top_k` 中 `rng = np.random.default_rng(seed)` 在函数内部创建，若多次调用且传相同 `seed`，每次生成的噪声会完全相同。
---
## 三、 运行结果
<img width="394" height="215" alt="6ffa83dc-917b-4660-aad8-db79fb460af6" src="https://github.com/user-attachments/assets/081f1d5e-09d2-4d5e-aadc-f2c304785b06" />
