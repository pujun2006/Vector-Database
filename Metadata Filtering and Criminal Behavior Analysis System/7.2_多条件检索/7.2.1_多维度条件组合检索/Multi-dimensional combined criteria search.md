Multi-dimensional combined criteria search.py代码实现了一个**多条件组合检索原型**，将**结构化/文本条件过滤**、**向量语义相似度计算**与**多维度指标加权排序**串联在一起。整体分为查询结构定义（`MultiConditionQuery`）、辅助工具函数（`_safe_min_max_norm`、`_apply_filters`）、核心检索函数（`combined_search`）以及示例运行入口。

---

### 1. 查询参数结构：`MultiConditionQuery`

使用 `@dataclass` 集中管理检索条件与排序超参数，支持按需启用或留空（`None`）：

* **检索与过滤字段：**
* `query_vector`：用户查询向量，用于语义相似度匹配。
* `brands`：品牌白名单（如 `["BrandA", "BrandB", "BrandC"]`），不传或为 `None` 则不过滤品牌。
* `price_range`：价格闭区间 `(min_price, max_price)`。
* `min_rating`：最低评分硬阈值。
* `keywords`：描述文本需命中的关键词列表；逻辑上为**多词之间逻辑或（OR）**，只要描述包含任意一个非空关键词即满足。


* **排序与输出字段：**
* `top_k`：最多返回的条数（默认 `5`）。
* `weights`：三元组 `(w_sim, w_price, w_rating)`，默认 `(0.5, 0.2, 0.3)`，分别对应**语义相似度**、**低价偏好得分**、**评分得分**。



---

### 2. 核心辅助函数解析

#### （1）`_safe_min_max_norm`：安全最小-最大归一化

* 先通过 `pd.to_numeric(..., errors="coerce").astype(float)` 将列转为浮点型。
* 计算极差 `s_max - s_min`；当列为空、存在无效极值或所有候选商品该指标完全相等（`np.isclose(s_max, s_min)`）时，避免除零异常，统一返回中性值 `0.5`。

#### （2）`_apply_filters`：多维条件布尔掩码过滤

* 初始化全 `True` 的布尔序列 `mask`，按条件逐步做逻辑与（`&=`）：
1. **品牌过滤：** `df["brand"].isin(query.brands)`。
2. **价格区间过滤：** 校验 `min_p <= max_p`（否则抛 `ValueError`），筛选 `min_p <= price <= max_p`。
3. **最低评分过滤：** 筛选 `rating >= query.min_rating`。
4. **关键词过滤：** 对每个非空关键词构造 `desc_series.str.contains(kw.strip(), case=False, na=False)`，用 `|=` 合并为任一命中即可，再与总 `mask` 求交集。


* 最后通过 `df.loc[mask].copy()` 返回独立的过滤后子表。

---

### 3. 核心检索流程：`combined_search`

1. **空表与权重校验：** 若 `items_df` 为空直接返回空副本；计算 `query.weights` 总和，若小于等于 `0` 抛 `ValueError`，否则做归一化处理，使三项权重之和恒为 `1.0`。
2. **多条件预过滤：** 调用 `_apply_filters` 筛出候选商品。若无任何商品满足条件，直接返回带 `cosine_similarity` 和 `score` 空列的 `DataFrame`。
3. **候选集语义相似度计算：**
* 将 `query_vector` 转为 `float32` 二维数组 `(1, D)`，并将 `filtered_df["vector"]` 堆叠为二维矩阵 `(M, D)`。
* 校验维度 `D` 是否一致，调用 `cosine_similarity` 计算余弦相似度，并用 `np.clip(similarities, 0.0, 1.0)` 规整得分范围。


4. **多维度综合打分：**
* 在 `filtered_df`（候选子集）内分别计算 `price` 和 `rating` 的归一化值。
* 采用 `low_price_score = 1.0 - price_norm` 表示**价格越低得分越高**，与 `cosine_similarity`、`rating_norm` 按归一化后的权重加权求和得到 `score`。


5. **稳定排序与截断：** 按 `["score", "cosine_similarity", "item_id"]`（方向 `[False, False, True]`）使用 `kind="mergesort"` 排序，保证并列分数下排序稳定，最后 `.head(query.top_k).reset_index(drop=True)` 输出。

---

### 4. 示例运行推演

输入共 5 件商品，查询条件为：品牌在 `BrandA / BrandB / BrandC`、价格 `[700, 1500]`、评分 `>= 4.2`、描述含 `"耳机"` 或 `"手表"`：

* **商品 1（降噪耳机，800，BrandA，4.3）：** 满足全部条件，进入候选集。
* **商品 2（运动手表，1200，BrandB，4.7）：** 满足全部条件，进入候选集。
* **商品 3（长续航耳机，900，BrandA，4.0）：** 评分 `4.0 < 4.2`，被过滤。
* **商品 4（健康监测手表，1100，BrandC，4.8）：** 满足全部条件，进入候选集。
* **商品 5（高保真音响，2000，BrandD，4.2）：** 品牌不在白名单、价格超 `1500`、描述也不含 `"耳机"`/`"手表"`，被过滤。

最终仅商品 `1`、`2`、`4` 进入相似度计算与多维加权排序，按综合 `score` 降序返回。
<img width="761" height="140" alt="85dc172d-58e1-41ed-9a09-7ead96765bae" src="https://github.com/user-attachments/assets/5a02569d-6027-42d9-bae8-07080207f184" />

---

### 5. 可进一步扩展的工程点

* **关键词匹配方式：** 当前 `keywords` 为“任一命中（OR）”；若业务需要“全部命中（AND）”或排除词（`exclude_keywords`），可在 `_apply_filters` 中增加对应参数。
* **归一化范围选择：** 当前是在**过滤后的候选集**上做 `MinMaxScaler` 归一化；若希望跨不同过滤条件保持同一把价格/评分标尺，可改为先在全量商品池计算归一化列再过滤。
* **数据规模扩展：** 当前基于内存 `DataFrame` 全量扫描掩码与精确余弦计算，适合中小规模内存数据集；数据量增大时可替换为向量数据库或索引引擎。
