import copy
import threading
import time
from collections import OrderedDict
from typing import Any, Callable, Dict, Optional


class LRUCache:
    """线程安全的 LRU 缓存实现。"""

    def __init__(self, capacity: int, copy_values: bool = True) -> None:
        if capacity <= 0:
            raise ValueError("capacity 必须大于 0")
        self.capacity: int = int(capacity)
        self.copy_values: bool = copy_values
        self._cache: OrderedDict[str, Any] = OrderedDict()
        self._lock = threading.RLock()
        self.hits: int = 0
        self.misses: int = 0

    def _wrap_output(self, value: Any) -> Any:
        return copy.deepcopy(value) if self.copy_values else value

    def _wrap_input(self, value: Any) -> Any:
        return copy.deepcopy(value) if self.copy_values else value

    def get(self, key: str) -> Optional[Any]:
        """获取缓存值；命中则移动到最近使用端（尾部）。"""
        with self._lock:
            if key not in self._cache:
                self.misses += 1
                return None
            self._cache.move_to_end(key, last=True)
            self.hits += 1
            return self._wrap_output(self._cache[key])

    def put(self, key: str, value: Any) -> None:
        """写入或更新缓存；超容量时淘汰最久未使用的头部元素。"""
        with self._lock:
            stored = self._wrap_input(value)
            if key in self._cache:
                self._cache[key] = stored
                self._cache.move_to_end(key, last=True)
                return

            if len(self._cache) >= self.capacity:
                self._cache.popitem(last=False)
            self._cache[key] = stored

    def invalidate(self, key: str) -> bool:
        """主动淘汰指定键，用于底层数据更新或删除后的缓存失效。"""
        with self._lock:
            return self._cache.pop(key, None) is not None

    def clear(self) -> None:
        """清空缓存。"""
        with self._lock:
            self._cache.clear()

    def stats(self) -> Dict[str, Any]:
        """返回缓存命中统计信息。"""
        with self._lock:
            total = self.hits + self.misses
            hit_rate = (self.hits / total) if total > 0 else 0.0
            return {
                "size": len(self._cache),
                "capacity": self.capacity,
                "hits": self.hits,
                "misses": self.misses,
                "hit_rate": round(hit_rate, 4),
            }

    def snapshot_keys(self) -> list[str]:
        """按从最久未使用到最近使用返回当前键列表。"""
        with self._lock:
            return list(self._cache.keys())


# 模拟数据库
database: Dict[str, Dict[str, Any]] = {
    "item_1": {"name": "降噪耳机", "price": 800, "rating": 4.5},
    "item_2": {"name": "运动手表", "price": 1200, "rating": 4.7},
    "item_3": {"name": "长续航耳机", "price": 900, "rating": 4.0},
    "item_4": {"name": "健康监测手表", "price": 1100, "rating": 4.8},
    "item_5": {"name": "高保真音响", "price": 2000, "rating": 4.2},
}


def query_item(
    item_id: str,
    cache: LRUCache,
    loader: Callable[[str], Optional[Dict[str, Any]]],
    simulated_delay: float = 0.2,
) -> Optional[Dict[str, Any]]:
    """先查 LRU 缓存，未命中则回源加载并回填缓存。"""
    cached_result = cache.get(item_id)
    if cached_result is not None:
        print(f"[缓存命中] {item_id}: {cached_result}")
        return cached_result

    db_result = loader(item_id)
    if db_result is None:
        print(f"[未找到] {item_id}")
        return None

    if simulated_delay > 0:
        time.sleep(simulated_delay)
    cache.put(item_id, db_result)
    print(f"[数据库回源] {item_id}: {db_result}")
    return copy.deepcopy(db_result)


if __name__ == "__main__":
    lru_cache = LRUCache(capacity=3)
    db_loader = lambda k: database.get(k)

    query_item("item_1", lru_cache, db_loader)
    query_item("item_2", lru_cache, db_loader)
    query_item("item_3", lru_cache, db_loader)
    query_item("item_1", lru_cache, db_loader)  # item_1 变为最近使用，最久未使用变为 item_2
    query_item("item_4", lru_cache, db_loader)  # 容量满（3），淘汰 item_2，缓存为 [item_3, item_1, item_4]
    query_item("item_3", lru_cache, db_loader)  # 命中 item_3，顺序变为 [item_1, item_4, item_3]

    print("当前缓存键顺序（旧 -> 新）:", lru_cache.snapshot_keys())
    print("缓存统计:", lru_cache.stats())

    # 演示底层数据更新后主动失效缓存
    database["item_3"]["price"] = 850
    lru_cache.invalidate("item_3")
    query_item("item_3", lru_cache, db_loader)
