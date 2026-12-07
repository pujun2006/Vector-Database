Intelligent Multi-Criteria Recommendation System.py代码实现了一个**结合向量语义相似度与多维度业务条件（价格区间、品牌偏好、最低评分）的推荐原型**。整体结构分为查询参数定义（`RecommendationQuery`）、辅助打分函数（`_min_max_normalize`、`_compute_price_fit_score`）、核心推荐流水线（`recommend_items`）以及示例运行脚本。

---

### 1. 查询数据结构：`RecommendationQuery`

使用 `@dataclass` 封装单次推荐请求的参数，避免散落的变量传参：

* **检索与过滤条件：** `query_vector`（查询向量）、`price_range`（可选价格区间 `(low, high)`）、`preferred_brand`（可选偏好品牌）、`min_rating`（最低评分硬门槛，默认 `0.0`）。
* **输出与权重配置：** `top_k`（返回条数，默认 `5`）；`weights` 默认为 `(0.45, 0.25, 0.15, 0.15)`，依次对应**语义相似度**、**评价得分**、**价格区间贴合度**、**品牌偏好得分**。

---

### 2. 核心辅助函数解析

#### （1）`_min_max_normalize`：安全最小-最大归一化

* 将数值列转为 `float` 并计算极差 `s_max - s_min`。
* **边界保护：** 当列为空、存在 `NaN` 极值，或所有候选商品的评分完全相同时（`np.isclose(s_max, s_min)`），分母为 `0` 会导致除零错误或 `NaN`，函数统一返回中性值 `0.5`。

#### （2）`_compute_price_fit_score`：价格区间贴合度打分

* 若未指定 `price_range`（为 `None`），返回中性分 `0.5`。
* 若 `low > high`，主动抛出 `ValueError` 校验非法区间。
* **分段计分：** 落在 `[low, high]` 区间内的商品得满分 `1.0`；低于 `low` 或高于 `high` 时，按超出幅度相对于区间跨度 `span = max(high - low, 1.0)` 的比例线性衰减，并用 `np.clip(..., 0.0, 1.0)` 截断到 `[0, 1]`。

---

### 3. 核心推荐流程：`recommend_items`

1. **计算语义相似度：** 将 `query_vector` 统一为二维数组，堆叠 `df["vector"]` 矩阵后计算 `cosine_similarity`，并用 `np.clip(raw_sim, 0.0, 1.0)` 规整相似度范围。
2. **执行硬条件过滤：** 先满足 `rating >= min_rating`；若传入了 `price_range`，再叠加 `price >= low` 且 `price <= high`。
3. **无结果兜底降级：** 当 `enable_fallback=True` 且硬过滤后 `candidates.empty` 时，将 `fallback_used` 置为 `True`，先放宽价格限制仅保留 `rating >= min_rating`；若仍为空，则退化为全量商品池，避免返回空列表导致页面无内容。
4. **多维打分与稳定排序：**
* 在当前 `candidates` 子集上归一化 `rating`，计算 `price_fit_score` 与 `brand_score`（命中偏好品牌为 `1.0`，否则 `0.0`；无偏好品牌时为 `0.5`）。
* 按 `weights` 加权求和得到 `score`。
* 使用 `sort_values` 按 `["score", "cosine_similarity", "item_id"]`（分别为 `[False, False, True]`）与 `kind="mergesort"` 排序，保证得分相同或完全一致时结果稳定可复现，最后取 `top_k` 并重置索引。



---

### 4. 示例运行推演

输入包含 4 件商品（101、103 为无线耳机，102、104 为智能手表），查询条件为 `price_range=(1000, 1300)`、`preferred_brand="BrandB"`、`min_rating=4.5`：

* **商品 101（价格 899）：** 低于价格下限 `1000`，被硬过滤剔除。
* **商品 103（价格 799，评分 4.2）：** 价格与评分均不满足硬条件，被剔除。
* **商品 102（价格 1299，品牌 BrandB，评分 4.8）：** 满足所有硬条件，且命中偏好品牌 `BrandB`（`brand_score = 1.0`）、价格在区间内（`price_fit_score = 1.0`）、语义向量 `[0.35, 0.40, 0.50]` 与 `[0.30, 0.40, 0.45]` 高度接近，综合得分最高，排第 1。
* **商品 104（价格 1199，品牌 BrandC，评分 4.6）：** 满足硬条件，价格在区间内（`price_fit_score = 1.0`），但品牌非 `BrandB`（`brand_score = 0.0`），综合得分低于商品 102，排第 2。
<img width="1270" height="120" alt="b8153098-d196-4820-8fb9-7008aea5ed4a" src="https://github.com/user-attachments/assets/dde1f64f-f72e-4554-bb02-e094251c7872" />

---

### 5. 值得留意的工程细节

* **归一化作用域：** `_min_max_normalize(candidates["rating"])` 是在**过滤后的候选集**上计算的；当候选集只有 1 条记录时，`s_max == s_min` 会返回 `0.5`，与多条记录时的相对排序语义略有差异，若需全局一致可改为先在全量池算好归一化列再过滤。
* **向量堆叠前提：** `np.vstack(df["vector"].to_numpy())` 要求每行 `vector` 长度相同且为数值序列；若存在缺失向量或变长数组，建议在入库或预处理阶段提前校验。
