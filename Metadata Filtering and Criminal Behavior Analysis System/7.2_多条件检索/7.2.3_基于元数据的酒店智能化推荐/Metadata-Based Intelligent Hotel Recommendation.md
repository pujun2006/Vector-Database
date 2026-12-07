Metadata-Based Intelligent Hotel Recommendation.py代码实现了一个**融合向量语义相似度与元数据条件的酒店推荐函数**，主要由两个辅助函数（`_compute_facility_match`、`_apply_metadata_filters`）、一个核心推荐函数（`recommend_hotels_by_metadata`）以及示例运行脚本组成。

---

### 1. 核心辅助函数解析

#### （1）`_compute_facility_match`：设施偏好匹配得分

* 若未传 `facilities` 或字典为空，返回中性分 `0.5`。
* 过滤出既存在于 `hotels_df` 列中、值又不为 `None` 的设施偏好项；若无有效项，同样返回 `0.5`。
* 对每个有效设施项统计 `df[col] == expected_val` 的命中次数，最后除以有效项数量，得到 `[0.0, 1.0]` 区间的匹配比例。

#### （2）`_apply_metadata_filters`：两级元数据过滤掩码

* 初始化全 `True` 的布尔序列 `mask`。
* **基础门槛（无论 `strict` 为 `True` 还是 `False` 都执行）：** 若指定了 `min_rating`，筛选 `rating >= min_rating`。
* **严格模式（`strict=True`）：**
* `price_range`：校验 `low <= high`（否则抛 `ValueError`），筛选 `low <= price <= high`。
* `max_distance`：筛选 `distance <= max_distance`。
* `facilities`：对有效设施字段做精确相等（`==`）过滤。


* **降级模式（`strict=False`）：** 放宽价格区间、距离上限与设施硬过滤，仅保留 `min_rating` 门槛，用于在严格条件无命中时兜底。

---

### 2. 核心推荐流程：`recommend_hotels_by_metadata`

1. **空表与维度校验：** 若 `hotels_df` 为空直接返回副本；将 `query_vector` 规整为 `(1, D)`，堆叠 `df["vector"]` 为 `(N, D)`，维度不一致时抛出 `ValueError`。
2. **计算语义相似度：** 调用 `cosine_similarity(q_vec, item_vecs)[0]` 计算余弦相似度，并用 `np.clip(..., 0.0, 1.0)` 规整范围。
3. **全池归一化与设施打分：** 在全量酒店上对 `price`、`rating`、`distance` 做 `MinMaxScaler` 归一化（保持跨不同查询的统一标尺），并计算 `facility_score`。
4. **过滤与降级兜底：**
* 先按 `strict=True` 生成掩码；若无任何匹配（`not mask.any()`）且 `enable_fallback=True`，将 `fallback_used` 设为 `True`，切换为 `strict=False` 再次筛选；若仍为空，则退化为全量酒店。
* 用 `.loc[mask].copy()` 构造 `candidates`，避免对 DataFrame 切片直接赋值产生副作用。


5. **多维加权打分与稳定排序：**
* 按 `weights` 读取各项权重（缺省时使用默认值 `0.45 / 0.20 / 0.20 / 0.10 / 0.05`）。
* 对 `price` 和 `distance` 取 `1.0 - *_normalized`（价格越低、距离越近得分越高），与 `cosine_similarity`、`rating_normalized`、`facility_score` 加权求和得到 `score`。
* 使用 `sort_values` 按 `["score", "cosine_similarity", "hotel_id"]`（方向 `[False, False, True]`）与 `kind="mergesort"` 稳定排序，最后取前 `top_k` 条并重置索引。



---

### 3. 示例运行推演

输入 5 家酒店，查询条件为 `price_range=(600, 1000)`、`min_rating=4.2`、`max_distance=3.0`、`facilities={"pool": "是", "wifi": "是"}`：

* **严格过滤阶段：**
* 酒店 1（800 元，评分 4.5，距离 2.0，泳池/Wi-Fi 均“是”）：全部满足，进入候选集。
* 酒店 2（400 元，评分 4.0，距离 5.0）：价格、评分、距离均不符，剔除。
* 酒店 3（1000 元，评分 4.8，距离 1.5，泳池/Wi-Fi 均“是”）：全部满足，进入候选集。
* 酒店 4（600 元，评分 4.2，距离 3.5，泳池/Wi-Fi 均“否”）：距离与设施不符，剔除。
* 酒店 5（1200 元，评分 4.7，距离 4.0）：价格与距离不符，剔除。


* **排序输出阶段：** 候选集仅剩酒店 1 与酒店 3（`fallback_used=False`）；两者 `facility_score` 均为 `1.0`，最终按综合 `score` 降序排列输出。
<img width="1129" height="120" alt="8def7e57-d7a0-4eac-a1bc-040a6b686655" src="https://github.com/user-attachments/assets/130bb974-c45e-424c-a98e-7b288ab1b9d0" />

---

### 4. 可继续完善的工程细节

* **权重归一化与异常值鲁棒性：** 若外部传入的 `weights` 之和不为 `1.0`，建议先做归一化再计算 `score`；若 `price` 或 `distance` 存在极端异常值，`MinMaxScaler` 会压缩正常区间的区分度，可按需改用分位数缩放或业务固定上下界。
* **缺失值与空结果列结构：** 当 `enable_fallback=False` 且 `candidates` 为空时，当前返回表缺少 `score` 和 `fallback_used` 列；若下游固定读取这两列，建议在提前返回时也补齐对应空列。
