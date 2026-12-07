Cache implementation based on the LRU strategy.py代码实现了一个**线程安全的 LRU（Least Recently Used，最近最少使用）内存缓存类 `LRUCache**`，以及一个带缓存穿透/回源逻辑的查询函数 `query_item` 和完整演示脚本。整体分为**缓存核心类**、**模拟数据源与查询包装**、**测试与失效演示入口**三部分。

---

### 1. 缓存核心类：`LRUCache`

内部使用 `collections.OrderedDict` 维护键的访问顺序（约定**尾部为最近使用 MRU**、**头部为最久未使用 LRU**），并通过 `threading.RLock` 保证多线程并发安全。

* **初始化与参数校验（`__init__`）：**
* 校验 `capacity > 0`（否则抛 `ValueError`），记录容量上限 `self.capacity`。
* `copy_values` 控制读写时是否通过 `copy.deepcopy` 做值隔离，防止调用方修改字典等可变对象时破坏缓存内部状态。
* 初始化 `hits` 与 `misses` 计数器用于统计命中率。


* **读取与顺序更新（`get`）：**
* 加锁检查 `key` 是否存在；未命中则 `misses += 1` 并返回 `None`。
* 命中时调用 `self._cache.move_to_end(key, last=True)` 把该键移到尾部标记为“最新使用”，`hits += 1`，返回深拷贝或原值。


* **写入与容量淘汰（`put`）：**
* 若 `key` 已存在，更新值并 `move_to_end(key, last=True)`。
* 若为新键且当前长度已达 `self.capacity`，调用 `self._cache.popitem(last=False)` 弹出头部（最久未使用）元素，再将新键值对插入尾部。


* **主动失效、清空与可观测性（`invalidate`、`clear`、`stats`、`snapshot_keys`）：**
* `invalidate(key)`：主动移除指定键，返回是否实际删除，适用于底层记录修改或删除后清理旧缓存。
* `clear()`：清空所有缓存项。
* `stats()`：返回 `size`、`capacity`、`hits`、`misses` 和保留 4 位小数的 `hit_rate`。
* `snapshot_keys()`：按“最久未使用 -> 最近使用”返回当前键列表，便于调试与验证淘汰顺序。



---

### 2. 检索查询包装：`query_item`

`query_item` 采用典型的旁路缓存（Cache-Aside）读取模式：

1. **先查缓存：** 调用 `cache.get(item_id)`；若非 `None` 直接命中返回，不触发慢查询延迟。
2. **未命中回源：** 调用 `loader(item_id)` 从 `database` 获取数据；若返回 `None` 直接打印未找到并返回 `None`。
3. **模拟延迟与回填：** 休眠 `simulated_delay` 秒模拟 I/O/检索开销，随后调用 `cache.put(item_id, db_result)` 写入缓存，并返回一份深拷贝结果。

---

### 3. 示例脚本执行过程

按顺序执行查询与操作时，内部状态变化如下：

1. 依次查询 `item_1`、`item_2`、`item_3`：全部回源加载，缓存顺序（旧 -> 新）为 `["item_1", "item_2", "item_3"]`。
2. 再次查询 `item_1`：缓存命中，`item_1` 移至尾部，顺序变为 `["item_2", "item_3", "item_1"]`。
3. 查询 `item_4`：未命中且容量已满（`3`），淘汰头部的 `item_2`，顺序变为 `["item_3", "item_1", "item_4"]`。
4. 查询 `item_3`：缓存命中，`item_3` 移至尾部，顺序变为 `["item_1", "item_4", "item_3"]`。
5. 打印键顺序与命中统计后，修改 `database["item_3"]["price"] = 850` 并调用 `lru_cache.invalidate("item_3")` 主动失效旧缓存，随后再次查询 `item_3`，触发重新回源并拿到更新后的价格 `850`。
<img width="814" height="255" alt="680618b9-158a-4a10-8278-8cc31b3ea674" src="https://github.com/user-attachments/assets/b9ab3ca4-7efa-4dc5-9df9-ba16c2be0003" />

---

### 4. 可继续扩展的工程点

* **过期时间（TTL）支持：** 若检索或推荐结果有时效要求，可在缓存条目中附带过期时间戳，在 `get` 时判断是否过期并清理。
* **组合检索结果缓存键规范化：** 当缓存对象从单条 `item_id` 扩展为“向量查询 + 元数据过滤条件 + 权重 + `top_k`”时，需将查询条件与权重序列化为稳定、唯一的缓存键（如规范化 JSON 或哈希摘要）。
