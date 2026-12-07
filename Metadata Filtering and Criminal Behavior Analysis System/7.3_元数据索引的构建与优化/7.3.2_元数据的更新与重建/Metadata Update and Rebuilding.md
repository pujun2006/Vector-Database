Metadata Update and Rebuilding.py代码实现了一个**支持增量维护与全量安全重建的内存元数据索引类 `MetadataIndex**`，涵盖数据结构设计、单条增/改/删、批量构建、影子全量重建以及区间/等值查询。

---

### 1. 数据结构与状态设计

`MetadataIndex` 内部维护了四块状态，保证不同维度索引与主键记录之间一致：

* `self.price_index`（`SortedList`）：存储 `(price, product_id)` 元组，按价格升序排列，支持对数级二分定位价格区间。
* `self.rating_index`（`SortedList`）：存储 `(rating, product_id)` 元组，按评分升序排列，支持评分区间或阈值查询。
* `self.brand_index`（`Dict[str, SortedList]`）：品牌倒排索引，将清洗后的品牌名映射到有序 `product_id` 集合，便于等值匹配与有序输出。
* `self._records`（`Dict[int, Dict[str, Any]]`）：主记录快照，以 `product_id` 为键保存当前标准化的元数据，使更新和删除时能直接查出旧值并精准清理旧索引。

---

### 2. 核心方法解析

#### （1）标准化与单条维护：`clear`、`_normalize_record`、`add_record`、`update_record`、`delete_record`

* **`_normalize_record(product_id, record)`：** 校验 `price`、`rating`、`brand` 是否齐全，并将字段统一转为 `int`、`float`、`float` 与去空格后的 `str`。
* **`add_record(record)`：** 先标准化记录；若 `pid` 已在 `_records` 中，先调用 `delete_record(pid)` 清理旧索引，再写入新索引与 `_records`，实现幂等覆盖（`upsert`）。
* **`update_record(product_id, new_data, upsert=False)`：**
* 若 `pid` 不存在：当 `upsert=False` 返回 `False`；当 `upsert=True` 时合并 `{"product_id": pid, **new_data}` 后调用 `add_record` 新增。
* 若 `pid` 存在：将 `new_data` 覆盖到 `existing` 上（未传入字段保留原值），再调用 `add_record` 完成旧键移除与新键写入。


* **`delete_record(product_id)`：** 从 `_records` 弹出旧记录；若不存在返回 `False`；否则用 `.discard(...)` 从 `price_index`、`rating_index` 和对应 `brand_index[brand]` 中移除，品牌桶为空时顺便删除键。

#### （2）批量构建与影子重建：`build_index`、`rebuild_index`

* **`build_index(df, reset=True)`：** 检查 `df.columns` 是否包含 `{"product_id", "price", "rating", "brand"}`；按 `reset` 决定是否先 `clear()`，随后遍历行数据调用 `add_record`，返回当前记录总数。
* **`rebuild_index(df)`：** 先实例化一个临时的 `shadow_index` 并调用 `build_index(df, reset=True)` 完成全量校验与构建；只有构建成功后，才将 `price_index`、`rating_index`、`brand_index` 和 `_records` 赋值给当前对象，防止构建失败或半成品状态污染现有索引。

#### （3）区间与品牌查询：`query_by_price`、`query_by_rating`、`query_by_brand`

* **`query_by_price(min_price, max_price)`：** 校验 `min_price <= max_price`，利用 `bisect_left((min_price, -inf))` 与 `bisect_right((max_price, +inf))` 定位闭区间下标范围，提取去重排序后的 `product_id` 列表。
* **`query_by_rating(min_rating, max_rating=None)`：** 下界用 `bisect_left((min_rating, -inf))` 定位；若指定 `max_rating` 则校验上下界并用 `bisect_right` 截断上界，否则查到索引末尾。
* **`query_by_brand(brand)`：** 对输入品牌名 `.strip()` 后查 `brand_index`，返回 `product_id` 列表，未命中返回 `[]`。

---

### 3. 示例脚本执行流程

1. **初始构建：** 将 5 条商品（ID `1..5`）写入 `MetadataIndex`，打印初始价格索引、评分索引与品牌索引。
2. **增量更新（商品 3）：** 将商品 `3` 的价格改为 `950`、评分改为 `4.5`、品牌改为 `"BrandE"`；旧键 `(900, 3)`、`(4.0, 3)` 与 `"BrandA"` 中的 `3` 被移除，新键写入对应索引。
3. **增量删除（商品 4）：** 移除商品 `4` 的主记录及价格、评分、品牌索引项。
4. **全量重建：** 使用 `rebuilt_df`（包含商品 `1`、`2`、`6`）调用 `rebuild_index`，原商品 `3`、`5` 被替换，新增商品 `6`，索引与主记录整体切换为新快照。
<img width="984" height="300" alt="bcdc3831-544a-4581-802c-2890489a5d13" src="https://github.com/user-attachments/assets/8efdcd39-8e24-44eb-91c8-0531da801a57" />

---

### 4. 可继续完善的工程点

* **多条件组合与排除过滤：** 目前三个查询方法是独立的；若业务需要组合多维交集（AND）、多品牌并集（OR）或排除特定品牌/区间，可在类内补充组合查询方法。
* **缺失值与类型异常容错：** 实际入库或更新时若遇到 `NaN`、`None` 或非数字价格/评分，建议在 `_normalize_record` 中明确拦截或转换，避免脏数据混入有序索引。
