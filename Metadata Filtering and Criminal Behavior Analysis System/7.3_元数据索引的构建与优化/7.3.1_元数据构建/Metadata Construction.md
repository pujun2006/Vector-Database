Metadata Construction.py代码实现了一个**基于内存的轻量级元数据索引类 `MetadataIndex**`，支持数值字段（价格、评分）的区间查询、枚举字段（品牌）的等值查询、多条件组合交集查询，以及单条记录的增量更新与删除。

---

### 1. 内部数据结构设计

`MetadataIndex` 在内存中维护了四套互补的数据结构，以兼顾范围检索效率与状态一致性：

| 属性 / 结构 | 类型 | 存储内容与作用 |
| --- | --- | --- |
| `self.price_index` | `SortedList` | 存储 `(price_val, pid)` 元组，按价格升序（同价按 `pid` 升序）排列，支持对数级二分定位与范围切片 |
| `self.rating_index` | `SortedList` | 存储 `(rating_val, pid)` 元组，按评分升序排列，支持评分阈值与区间查询 |
| `self.brand_index` | `Dict[str, SortedList]` | 倒排索引：将标准化后的品牌名映射到有序的 `SortedList`（存放 `pid`），实现品牌精确匹配与有序输出 |
| `self._records` | `Dict[int, dict]` | 主记录字典：`pid -> {"product_id": ..., "price": ..., "rating": ..., "brand": ...}`，用于更新或删除时快速查出旧值并精准清理索引 |

---

### 2. 核心方法解析

#### （1）生命周期与单条维护：`clear`、`upsert_item`、`remove_item`

* **`clear()`：** 清空 `price_index`、`rating_index`、`brand_index` 和 `_records`，用于重置索引。
* **`upsert_item(product_id, price, rating, brand)`：**
* 先做类型与格式归一化：`pid = int(product_id)`、`price_val = float(price)`、`rating_val = float(rating)`、`brand_val = str(brand).strip()`。
* **先删旧再插新：** 若 `pid` 已存在于 `self._records`，先调用 `self.remove_item(pid)` 移除旧的价格、评分和品牌索引项，避免同一商品在索引中留下重复或过期条目。
* 写入新的 `(price_val, pid)`、`(rating_val, pid)`、`pid` 及 `_records[pid]`。


* **`remove_item(product_id)`：**
* 从 `self._records.pop(pid, None)` 取出旧记录；若不存在直接返回 `False`。
* 使用 `.discard(...)` 安全移除价格、评分和品牌索引中的对应项；若某品牌下的 `SortedList` 为空，则删除该品牌键，避免空桶堆积。



#### （2）批量构建：`build_index(df, reset=True)`

* 先校验 `df.columns` 是否包含 `{"product_id", "price", "rating", "brand"}`，缺失时抛出 `ValueError`。
* 若 `reset=True`，先调用 `self.clear()` 全量重建；否则在现有索引基础上增量写入。
* 使用 `df.itertuples(index=False)` 遍历行数据并逐条调用 `upsert_item`。

#### （3）安全区间查询：`_range_query_sorted_pair`、`query_by_price`、`query_by_rating`

* `_range_query_sorted_pair` 接收 `(metric_value, product_id)` 组成的 `SortedList` 以及可选的 `min_val`、`max_val`。
* 若同时提供上下界且 `min_val > max_val`，抛出 `ValueError`。
* **二分边界定位：**
* 下界使用 `bisect_left((float(min_val), float("-inf")))`，找到第一个**第一维大于等于 `min_val**` 的位置，不依赖 `product_id` 是否为正数。
* 上界使用 `bisect_right((float(max_val), float("inf")))`，找到最后一个**第一维小于等于 `max_val**` 的位置之后一位。


* 收集 `[left_idx, right_idx)` 内的 `product_id`，去重后按升序列表返回；`query_by_price` 与 `query_by_rating` 分别复用该方法。

#### （4）品牌与多条件组合查询：`query_by_brand`、`query_combined`

* **`query_by_brand(brand)`：** 对传入的 `brand` 做 `.strip()` 后查 `self.brand_index`，返回 `product_id` 列表；未命中返回 `[]`。
* **`query_combined(price_range, rating_range, brands)`：**
* 各指定条件各自生成候选 `product_id` 集合（其中 `brands` 为多品牌逻辑或 `OR` 的并集）。
* 多个条件之间通过 `set.intersection(*candidate_sets)` 求交集（逻辑与 `AND`），最终返回排序后的 `product_id` 列表；若所有条件均为 `None`，则返回全量已索引的 `product_id`。



---

### 3. 示例脚本执行过程

1. **初始建索引：** 将 5 条商品（ID `1..5`）写入 `MetadataIndex`。
2. **单条件与组合查询：**
* 价格 `[800, 1200]` 命中商品 `1 (800)`、`2 (1200)`、`3 (900)`、`4 (1100)`。
* 评分 `>= 4.5` 命中商品 `2 (4.7)`、`4 (4.8)`。
* 品牌 `"BrandA"` 命中商品 `1`、`3`。
* 组合条件（价格 `700~1300`、评分 `>= 4.2`、品牌 `BrandA` 或 `BrandB`）求交集后得到商品 `1`、`2`。


3. **增量更新与删除：**
* 将商品 `1` 的评分更新为 `4.6` 后，再查评分 `>= 4.5`，结果变为 `[1, 2, 4]`。
* 删除商品 `2` 后，再查价格 `[800, 1200]`，商品 `2` 已不再出现，结果为 `[1, 3, 4]`。

<img width="620" height="160" alt="41100af0-b1f8-433a-b717-54370b6368b7" src="https://github.com/user-attachments/assets/2978c25f-e099-401f-bba1-54620d3975fd" />


---

### 4. 适用边界与可扩展点

* **适用场景：** 适合单机内存中的中小规模数据集、本地原型或作为向量检索前的内存级标量过滤层。
* **潜在改进：** 若需支持“不包含某些品牌（排除条件）”、多值标签字段（如 `tags: List[str]`）或百万级以上数据量与持久化/并发控制，可在该类基础上扩展倒排集合运算，或接入专业向量/搜索引擎的标量索引。
