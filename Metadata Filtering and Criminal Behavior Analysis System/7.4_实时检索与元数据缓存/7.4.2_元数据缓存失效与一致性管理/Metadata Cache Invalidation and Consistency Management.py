import copy
import random
import threading
import time
from collections import OrderedDict
from typing import Any, Callable, Dict, List, Optional, Tuple


class ConsistentMetadataCache:
    """支持 TTL + 抖动、版本号防乱序回填、主动失效与派生键联动的元数据缓存。"""

    def __init__(
        self,
        database: Dict[str, Dict[str, Any]],
        capacity: int = 1000,
        expiration_time: float = 5.0,
        jitter_ratio: float = 0.2,
        null_ttl: float = 1.0,
        loader_delay: float = 0.0,
    ) -> None:
        if capacity <= 0:
            raise ValueError("capacity 必须大于 0")
        if expiration_time <= 0:
            raise ValueError("expiration_time 必须大于 0")

        self.database: Dict[str, Dict[str, Any]] = copy.deepcopy(database)
        # 为每条记录维护单调递增版本号，用于防止并发读写下的旧值回填
        self._versions: Dict[str, int] = {k: 1 for k in self.database}

        self.capacity: int = int(capacity)
        self.expiration_time: float = float(expiration_time)
        self.jitter_ratio: float = max(0.0, float(jitter_ratio))
        self.null_ttl: float = max(0.0, float(null_ttl))
        self.loader_delay: float = max(0.0, float(loader_delay))

        # OrderedDict 维护 LRU 顺序；条目存储 (value_or_none, version, expire_at, is_null)
        self._cache: OrderedDict[str, Tuple[Optional[Dict[str, Any]], int, float, bool]] = OrderedDict()
        # 关联派生缓存（如过滤结果、排序结果）的失效回调
        self._on_invalidate_callbacks: List[Callable[[str], None]] = []
        self._lock = threading.RLock()

    def register_invalidation_hook(self, callback: Callable[[str], None]) -> None:
        """注册元数据变更或失效时的联动回调（例如清理派生过滤/排序缓存）。"""
        with self._lock:
            self._on_invalidate_callbacks.append(callback)

    def _compute_expire_at(self, base_ttl: float) -> float:
        jitter = base_ttl * self.jitter_ratio * random.uniform(-1.0, 1.0)
        return time.monotonic() + max(0.05, base_ttl + jitter)

    def _is_expired(self, expire_at: float) -> bool:
        return time.monotonic() >= expire_at

    def _evict_if_needed(self) -> None:
        while len(self._cache) >= self.capacity:
            self._cache.popitem(last=False)

    def _notify_hooks(self, key: str) -> None:
        hooks = list(self._on_invalidate_callbacks)
        for hook in hooks:
            hook(key)

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        """读取元数据：命中且未过期返回副本；否则回源加载并按版本号安全回填。"""
        with self._lock:
            entry = self._cache.get(key)
            if entry is not None:
                val, ver, expire_at, is_null = entry
                if not self._is_expired(expire_at):
                    self._cache.move_to_end(key, last=True)
                    print(f"[缓存命中] {key} (v={ver})")
                    return None if is_null else copy.deepcopy(val)
                # 已过期，移除旧条目
                del self._cache[key]

        # 缓存未命中或已过期，回源读取当前快照与版本号
        with self._lock:
            db_snapshot = copy.deepcopy(self.database.get(key))
            read_version = self._versions.get(key, 0)

        if self.loader_delay > 0:
            time.sleep(self.loader_delay)

        with self._lock:
            current_version = self._versions.get(key, 0)
            # 若回源期间数据已被更新/删除（版本号变化），丢弃陈旧回填，避免旧值覆盖新状态
            if current_version != read_version:
                print(f"[跳过陈旧回填] {key}: 读取版本 v{read_version} != 当前版本 v{current_version}")
                return copy.deepcopy(self.database.get(key))

            if db_snapshot is None:
                if self.null_ttl > 0:
                    self._evict_if_needed()
                    self._cache[key] = (None, current_version, self._compute_expire_at(self.null_ttl), True)
                print(f"[源库无记录] {key}")
                return None

            self._evict_if_needed()
            self._cache[key] = (
                copy.deepcopy(db_snapshot),
                current_version,
                self._compute_expire_at(self.expiration_time),
                False,
            )
            print(f"[回源并回填] {key} (v={current_version}): {db_snapshot}")
            return copy.deepcopy(db_snapshot)

    def update(self, key: str, new_data: Dict[str, Any]) -> None:
        """先更新源数据与版本号，再主动失效缓存并触发关联回调。"""
        with self._lock:
            self.database[key] = copy.deepcopy(new_data)
            self._versions[key] = self._versions.get(key, 0) + 1
            new_ver = self._versions[key]
            self._cache.pop(key, None)
            print(f"[更新源库并失效缓存] {key} -> v{new_ver}, data={new_data}")
        self._notify_hooks(key)

    def delete(self, key: str) -> bool:
        """删除源数据并失效缓存（写入短 TTL 空值标记防止短时穿透）。"""
        existed = False
        with self._lock:
            if key in self.database:
                del self.database[key]
                existed = True
            self._versions[key] = self._versions.get(key, 0) + 1
            ver = self._versions[key]
            self._cache.pop(key, None)
            if self.null_ttl > 0:
                self._evict_if_needed()
                self._cache[key] = (None, ver, self._compute_expire_at(self.null_ttl), True)
            print(f"[删除源库并失效缓存] {key} (v={ver}), existed={existed}")
        self._notify_hooks(key)
        return existed


if __name__ == "__main__":
    init_db = {
        "item_1": {"name": "降噪耳机", "price": 800, "rating": 4.5},
        "item_2": {"name": "运动手表", "price": 1200, "rating": 4.7},
        "item_3": {"name": "长续航耳机", "price": 900, "rating": 4.0},
    }

    cache = ConsistentMetadataCache(
        database=init_db,
        capacity=100,
        expiration_time=5.0,
        jitter_ratio=0.1,
        null_ttl=1.5,
    )
    cache.register_invalidation_hook(lambda k: print(f"  -> [联动钩子] 清理与 {k} 相关的检索/排序缓存"))

    print("=== 1. 首次查询 item_1 ===")
    print(cache.get("item_1"))

    print("\n=== 2. 再次查询 item_1（命中）===")
    print(cache.get("item_1"))

    print("\n=== 3. 等待过期后查询 item_1 ===")
    time.sleep(5.6)
    print(cache.get("item_1"))

    print("\n=== 4. 更新 item_2 并查询 ===")
    cache.update("item_2", {"name": "运动手环", "price": 1000, "rating": 4.6})
    print(cache.get("item_2"))

    print("\n=== 5. 删除 item_3 并查询（安全返回 None，不抛 KeyError）===")
    cache.delete("item_3")
    print("查询结果:", cache.get("item_3"))
