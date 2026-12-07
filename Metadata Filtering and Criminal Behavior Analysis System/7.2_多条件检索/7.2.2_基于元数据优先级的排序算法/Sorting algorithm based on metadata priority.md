Sorting algorithm based on metadata priority.py代码实现了一个**融合向量语义相似度与元数据优先级排序的酒店推荐原型**。整体结构分为查询配置数据类（`HotelPriorityQuery`）、子指标打分与权重计算辅助函数、核心排序流水线（`rank_hotels_by_metadata_priority`）以及示例运行脚本。

---

### 1. 查询配置：`HotelPriorityQuery`

使用 `@dataclass` 统一封装单次检索的输入条件、优先级配置与排序参数：

* **核心过滤与偏好参数：** `query_vector`（查询向量）、`price_range`（可选价格区间 `(low, high)`）、`min_rating`（最低评分门槛）、`max_distance`（最大距离上限）、`preferred_facilities`（设施偏好字典，如 `{"pool": "是", "wifi": "是"}`）。
* **元数据优先级与总权重：** `metadata_priority` 默认设定 `rating: 3`、`price: 2`、`distance: 1`、`facilities: 2`；`similarity_weight` 与 `metadata_total_weight` 默认各占 `0.50`，用于控制语义匹配与元数据优先级之间的总分分配。

---

### 2. 辅助函数解析

#### （1）`_safe_norm`：安全归一化

* 将数值序列转为 `float`，计算极差 `s_max - s_min`。
* 当序列为空、存在空极值或候选集内所有值完全相同时（`np.isclose(s_max, s_min)`），避免除零或 `NaN`，统一返回中性分 `0.5`。

#### （2）`_price_range_score`：价格区间贴合度打分

* 若未提供 `price_range`，退化为“价格越低得分越高”（`1.0 - _safe_norm(p)`）。
* 若 `low > high`，抛出 `ValueError`。
* 价格落在 `[low, high]` 区间内得 `1.0`；低于 `low` 或高于 `high` 时，按超出差值除以跨度 `span = max(high - low, 1.0)` 的比例线性扣减，并用 `np.clip` 限制在 `[0.0, 1.0]`。

#### （3）`_facility_score`：设施偏好匹配得分

* 统计 `preferred_facilities` 中有效列名与目标值相等的比例，返回 `[0.0, 1.0]` 的匹配分；若未指定设施偏好或无有效列，则返回中性分 `0.5`。

#### （4）`_normalize_priority_weights`：优先级动态权重分配

* 读取 `rating`、`price`、`distance`、`facilities` 的优先级等级（负数按 `0` 处理），按各维度优先级占优先级总和的比例分配 `total_budget`（即 `metadata_total_weight`）。
* 在默认配置下，优先级之和为 `3 + 2 + 1 + 2 = 8`，四项元数据在 `0.50` 总预算中的实际权重分别为：
* `rating`：`0.50 * (3 / 8) = 0.1875`
* `price`：`0.50 * (2 / 8) = 0.1250`
* `distance`：`0.50 * (1 / 8) = 0.0625`
* `facilities`：`0.50 * (2 / 8) = 0.1250`



#### （5）`_filter_hotels`：硬性门槛过滤

* 按 `min_rating` 筛选；当 `strict_distance=True` 且设置了 `max_distance` 时，进一步筛选 `distance <= max_distance`。

---

### 3. 核心排序流程：`rank_hotels_by_metadata_priority`

1. **计算语义相似度：** 将 `query_vector` 统一为 `(1, D)`，堆叠 `df["vector"]` 为 `(N, D)` 后计算余弦相似度，并截断到 `[0.0, 1.0]`。
2. **硬条件过滤与降级兜底：** 先调用 `_filter_hotels(..., strict_distance=True)`；若结果为空，将 `fallback_used` 设为 `True`，放宽 `max_distance` 再次筛选；若仍为空，则退化为全量酒店池，避免空结果中断推荐。
3. **计算元数据分与综合总分：**
* 计算 `rating_s`（归一化评分）、`price_fit_score`（价格区间贴合度）、`distance_s`（距离越近得分越高，即 `1.0 - _safe_norm(distance)`）和 `facility_score`。
* 加权汇总得到 `metadata_score`，再结合 `similarity_weight * cosine_similarity` 得到最终 `score`。


4. **稳定排序与截断：** 按 `["score", "metadata_score", "cosine_similarity", "hotel_id"]`（方向 `[False, False, False, True]`）采用 `kind="mergesort"` 排序，最后取前 `top_k` 条并重置行索引。

---

### 4. 示例运行推演

输入 5 家酒店，查询条件为 `price_range=(600, 1000)`、`min_rating=4.2`、`max_distance=3.0`、偏好泳池与 Wi-Fi 均为 `"是"`：

* **硬条件过滤阶段：**
* 酒店 1（800 元，评分 4.5，距离 2.0）：满足 `min_rating` 与 `max_distance`，保留。
* 酒店 2（400 元，评分 4.0，距离 5.0）：评分与距离均不达标，剔除。
* 酒店 3（1000 元，评分 4.8，距离 1.5）：满足 `min_rating` 与 `max_distance`，保留。
* 酒店 4（600 元，评分 4.2，距离 3.5）：距离 `3.5 > 3.0`，不满足严格距离条件，剔除。
* 酒店 5（1200 元，评分 4.7，距离 4.0）：距离 `4.0 > 3.0`，剔除。


* **打分与排序阶段：** 仅酒店 1 与酒店 3 进入候选集。两者价格均在 `[600, 1000]` 内（`price_fit_score = 1.0`），且泳池与 Wi-Fi 均匹配（`facility_score = 1.0`）；随后按语义相似度、评分与距离的子得分及对应优先级权重综合计算 `score` 并降序输出。
<img width="1449" height="131" alt="82582f44-1763-482f-9df3-405583f97ed1" src="https://github.com/user-attachments/assets/7f5c4b34-2d80-4ffe-9a32-6ca66163295e" />

---

### 5. 值得留意的工程细节

* **候选集内归一化与价格硬过滤的配合：** 当前 `_safe_norm` 在 `candidates` 上执行；若候选集数量较少，局部最大/最小值会放大细微差异。若希望跨不同查询保持一致的评分/距离标尺，可改为先在全量数据上计算归一化列（或采用固定业务上下界）。
* **向量字段类型假设：** `np.vstack(df["vector"].to_numpy())` 要求每行 `vector` 为等长数值序列；生产环境中建议在入库校验阶段确保向量维度一致且无缺失值。
