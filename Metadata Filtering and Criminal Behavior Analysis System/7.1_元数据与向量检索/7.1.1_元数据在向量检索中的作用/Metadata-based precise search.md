Metadata-based precise search.py代码实现了一个**基于元数据预过滤 + 余弦相似度排序**的商品向量检索函数 `search_items_with_metadata`。相比最初的全量算分后再过滤，它的核心改进是**先用元数据缩小候选集，再对候选子集向量计算相似度**，同时加入了输入校验、空结果处理和稳定排序。

---

### 1. 整体执行流程

1. **校验输入形状与维度：** 确保 `item_vectors` 是二维数组且行数匹配 `item_metadata`，`query_vector` 能统一为 `(1, D)` 并与向量维度 `D` 一致。
2. **元数据布尔过滤与索引定位：** 用 `category == selected_category` 且 `price <= max_price` 生成布尔掩码，通过 `np.flatnonzero(mask)` 拿到符合条件的**行位置索引**（`0..N-1`）。
3. **空候选集短路返回：** 若没有任何商品满足条件，直接返回带 `cosine_similarity` 列且结构一致的空 `DataFrame`。
4. **子集余弦相似度计算：** 仅取出 `candidate_pos` 对应的子向量矩阵，调用 `cosine_similarity(query_2d, candidate_vectors)[0]` 计算一维相似度数组。
5. **结果拼装、稳定排序与截断：** 将相似度写入对应行的副本，先按 `cosine_similarity` 降序、再按 `item_id` 升序排列（`mergesort` 保证稳定性），最后取前 `top_k` 条并重置行索引。

---

### 2. 关键代码细节解析

| 代码片段 | 作用与设计意图 |
| --- | --- |
| `query_2d = query_2d.reshape(1, -1)` | `cosine_similarity` 要求二维输入；这样无论是传入一维 `(3,)` 还是二维 `(1, 3)` 查询向量都能正常处理。 |
| `mask = (...).to_numpy()` + `np.flatnonzero(mask)` | 将 Pandas 布尔序列转为 NumPy 数组并提取 `True` 的位置下标，便于后续直接用位置切片 `item_vectors[candidate_pos]` 和 `iloc`。 |
| `empty_df = item_metadata.iloc[0:0].copy()` | 保留原表列名与数据类型（`dtype`），并显式添加 `float64` 类型的 `cosine_similarity` 列，避免无匹配时下游代码因缺列或类型推断异常报错。 |
| `results = item_metadata.iloc[candidate_pos].copy()` | 使用 `.copy()` 避免在原 `item_metadata` 上产生 `SettingWithCopyWarning` 或意外修改原始元数据表。 |
| `sort_values(..., kind="mergesort")` | 在相似度相同（并列）时按 `item_id` 升序打破平局，且 `mergesort` 为稳定排序，保证多次运行结果一致。 |
| `.head(top_k).reset_index(drop=True)` | 截断返回数量并将索引规整为 `0, 1, 2, ...`，方便后续按位置遍历或序列化输出。 |

---

### 3. 示例运行推演

给定 4 条商品数据与 `query_vector = [0.2, 0.2, 0.2]`，筛选条件为 `category == "electronics"` 且 `price <= 600`：

* **索引 0（`item_id=1`，`electronics`，`price=500`）：** 满足条件，保留。
* **索引 1（`item_id=2`，`fashion`，`price=150`）：** 类目不符，过滤掉。
* **索引 2（`item_id=3`，`electronics`，`price=700`）：** 价格超过 `600`，过滤掉。
* **索引 3（`item_id=4`，`fashion`，`price=100`）：** 类目不符，过滤掉。

最终只有 `candidate_pos = array([0])` 进入相似度计算，返回 `item_id=1` 的行及其 `cosine_similarity` 分数。
<img width="520" height="81" alt="c0179e33-0bb0-48e8-bea7-54ff75fb54c6" src="https://github.com/user-attachments/assets/f6c973c5-469d-4042-87cf-7c5e44488eef" />

---

### 4. 潜在注意点与可扩展方向

* **DataFrame 索引前提：** 代码假设 `item_metadata` 的行顺序与 `item_vectors` 的行号一一对应；若外部传入的 `item_metadata` 经过过滤或乱序且未重置行号，使用 `iloc[candidate_pos]` 仍按**位置**取行，但需确保两者的行对齐关系成立。
* **过滤条件扩展：** 当前 `selected_category` 和 `max_price` 是硬编码参数；若后续需要支持多选类目、价格区间或动态过滤条件，可将条件封装为筛选函数或字典参数传入。
* **规模上限：** 该实现基于内存全量扫描元数据掩码与精确余弦计算，适合中小规模数据集；数据量增大时，建议结合向量索引（如 FAISS）或支持标量过滤的向量数据库。
