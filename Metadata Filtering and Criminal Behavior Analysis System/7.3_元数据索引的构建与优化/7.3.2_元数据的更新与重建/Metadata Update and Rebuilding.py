from typing import Any, Dict, List, Optional
import pandas as pd
from sortedcontainers import SortedList


class MetadataIndex:
    """支持增量更新与全量安全重建的内存元数据索引。"""

    def __init__(self) -> None:
        self.price_index: SortedList = SortedList()
        self.rating_index: SortedList = SortedList()
        self.brand_index: Dict[str, SortedList] = {}
        # 主记录快照：product_id -> 规范化后的当前元数据
        self._records: Dict[int, Dict[str, Any]] = {}

    def clear(self) -> None:
        """清空所有索引与主记录。"""
        self.price_index.clear()
        self.rating_index.clear()
        self.brand_index.clear()
        self._records.clear()

    @staticmethod
    def _normalize_record(product_id: int, record: Dict[str, Any]) -> Dict[str, Any]:
        """校验并标准化单条元数据。"""
        required = ("price", "rating", "brand")
        missing = [k for k in required if k not in record]
        if missing:
            raise ValueError(f"元数据缺少必要字段: {missing}")

        return {
            "product_id": int(product_id),
            "price": float(record["price"]),
            "rating": float(record["rating"]),
            "brand": str(record["brand"]).strip(),
        }

    def add_record(self, record: Dict[str, Any]) -> None:
        """新增或覆盖单条商品元数据索引（幂等 upsert）。"""
        norm = self._normalize_record(record["product_id"], record)
        pid = norm["product_id"]

        # 若已存在旧记录，先清理旧索引项，避免重复或幽灵键
        if pid in self._records:
            self.delete_record(pid)

        self.price_index.add((norm["price"], pid))
        self.rating_index.add((norm["rating"], pid))

        brand = norm["brand"]
        if brand not in self.brand_index:
            self.brand_index[brand] = SortedList()
        self.brand_index[brand].add(pid)

        self._records[pid] = norm

    def update_record(self, product_id: int, new_data: Dict[str, Any], upsert: bool = False) -> bool:
        """
        增量更新单条商品元数据：
        - 仅更新传入的字段（未传入的保留原值）
        - 若记录不存在且 upsert=False，返回 False
        """
        pid = int(product_id)
        existing = self._records.get(pid)
        if existing is None:
            if not upsert:
                return False
            merged = {"product_id": pid, **new_data}
            self.add_record(merged)
            return True

        merged = {**existing, **new_data, "product_id": pid}
        self.add_record(merged)
        return True

    def delete_record(self, product_id: int) -> bool:
        """增量删除单条商品索引；不存在返回 False。"""
        pid = int(product_id)
        old = self._records.pop(pid, None)
        if old is None:
            return False

        self.price_index.discard((old["price"], pid))
        self.rating_index.discard((old["rating"], pid))

        brand_ids = self.brand_index.get(old["brand"])
        if brand_ids is not None:
            brand_ids.discard(pid)
            if len(brand_ids) == 0:
                del self.brand_index[old["brand"]]

        return True

    def build_index(self, df: pd.DataFrame, reset: bool = True) -> int:
        """从 DataFrame 构建索引，返回成功索引的记录数。"""
        required_cols = {"product_id", "price", "rating", "brand"}
        missing = required_cols - set(df.columns)
        if missing:
            raise ValueError(f"DataFrame 缺少必要字段: {sorted(missing)}")

        if reset:
            self.clear()

        for row in df.itertuples(index=False):
            self.add_record(
                {
                    "product_id": row.product_id,
                    "price": row.price,
                    "rating": row.rating,
                    "brand": row.brand,
                }
            )
        return len(self._records)

    def rebuild_index(self, df: pd.DataFrame) -> int:
        """
        全量重建索引（影子构建 + 原子替换）：
        先在临时实例中构建并校验，成功后再替换当前索引结构，避免半成品污染线上状态。
        """
        shadow_index = MetadataIndex()
        count = shadow_index.build_index(df, reset=True)

        self.price_index = shadow_index.price_index
        self.rating_index = shadow_index.rating_index
        self.brand_index = shadow_index.brand_index
        self._records = shadow_index._records
        return count

    def query_by_price(self, min_price: float, max_price: float) -> List[int]:
        """按价格闭区间查询 product_id。"""
        if min_price > max_price:
            raise ValueError("min_price 不能大于 max_price")
        left = self.price_index.bisect_left((float(min_price), float("-inf")))
        right = self.price_index.bisect_right((float(max_price), float("inf")))
        ids = {self.price_index[i][1] for i in range(left, right)}
        return sorted(ids)

    def query_by_rating(self, min_rating: float, max_rating: Optional[float] = None) -> List[int]:
        """按评分区间查询 product_id。"""
        left = self.rating_index.bisect_left((float(min_rating), float("-inf")))
        if max_rating is not None:
            if min_rating > max_rating:
                raise ValueError("min_rating 不能大于 max_rating")
            right = self.rating_index.bisect_right((float(max_rating), float("inf")))
        else:
            right = len(self.rating_index)
        ids = {self.rating_index[i][1] for i in range(left, right)}
        return sorted(ids)

    def query_by_brand(self, brand: str) -> List[int]:
        """按品牌查询有序 product_id 列表。"""
        brand_ids = self.brand_index.get(str(brand).strip())
        return list(brand_ids) if brand_ids else []


if __name__ == "__main__":
    data = {
        "product_id": [1, 2, 3, 4, 5],
        "name": ["降噪耳机", "运动手表", "长续航耳机", "健康监测手表", "高保真音响"],
        "price": [800, 1200, 900, 1100, 2000],
        "rating": [4.3, 4.7, 4.0, 4.8, 4.2],
        "brand": ["BrandA", "BrandB", "BrandA", "BrandC", "BrandD"],
    }
    df = pd.DataFrame(data)

    index = MetadataIndex()
    index.build_index(df)

    print("初始价格索引:", index.price_index)
    print("初始品牌索引:", {k: list(v) for k, v in index.brand_index.items()})

    # 1. 增量更新商品 3
    index.update_record(3, {"price": 950, "rating": 4.5, "brand": "BrandE"})
    print("\n更新商品 3 后价格索引:", index.price_index)
    print("更新商品 3 后品牌索引:", {k: list(v) for k, v in index.brand_index.items()})

    # 2. 增量删除商品 4
    index.delete_record(4)
    print("\n删除商品 4 后评分索引:", index.rating_index)

    # 3. 全量重建索引（影子构建 + 原子替换）
    rebuilt_df = pd.DataFrame(
        {
            "product_id": [1, 2, 6],
            "price": [790, 1250, 1599],
            "rating": [4.4, 4.7, 4.9],
            "brand": ["BrandA", "BrandB", "BrandF"],
        }
    )
    total = index.rebuild_index(rebuilt_df)
    print(f"\n全量重建完成（共 {total} 条）后记录数:", len(index._records))
    print("重建后价格索引:", index.price_index)
    print("重建后品牌索引:", {k: list(v) for k, v in index.brand_index.items()})
