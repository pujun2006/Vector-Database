from typing import Dict, Iterable, List, Optional, Set, Tuple
import pandas as pd
from sortedcontainers import SortedList


class MetadataIndex:
    """面向数值范围与枚举/等值过滤的内存元数据索引。"""

    def __init__(self) -> None:
        # 存储 (metric_value, product_id)，利用有序性支持高效范围查询
        self.price_index: SortedList = SortedList()
        self.rating_index: SortedList = SortedList()
        # 枚举字段倒排索引：brand -> 有序 product_id 集合/列表
        self.brand_index: Dict[str, SortedList] = {}
        # 主记录表：product_id -> 标准化元数据字典，便于更新/删除时精确定位旧值
        self._records: Dict[int, dict] = {}

    def clear(self) -> None:
        """清空所有索引与记录。"""
        self.price_index.clear()
        self.rating_index.clear()
        self.brand_index.clear()
        self._records.clear()

    def upsert_item(
        self,
        product_id: int,
        price: float,
        rating: float,
        brand: str,
    ) -> None:
        """新增或更新单条商品的元数据索引。"""
        pid = int(product_id)
        price_val = float(price)
        rating_val = float(rating)
        brand_val = str(brand).strip()

        # 若已存在旧记录，先从各索引中移除旧键，避免产生重复或过期索引项
        if pid in self._records:
            self.remove_item(pid)

        self.price_index.add((price_val, pid))
        self.rating_index.add((rating_val, pid))

        if brand_val not in self.brand_index:
            self.brand_index[brand_val] = SortedList()
        self.brand_index[brand_val].add(pid)

        self._records[pid] = {
            "product_id": pid,
            "price": price_val,
            "rating": rating_val,
            "brand": brand_val,
        }

    def remove_item(self, product_id: int) -> bool:
        """按 product_id 删除索引条目；不存在则返回 False。"""
        pid = int(product_id)
        old = self._records.pop(pid, None)
        if old is None:
            return False

        self.price_index.discard((old["price"], pid))
        self.rating_index.discard((old["rating"], pid))

        brand_list = self.brand_index.get(old["brand"])
        if brand_list is not None:
            brand_list.discard(pid)
            if len(brand_list) == 0:
                del self.brand_index[old["brand"]]

        return True

    def build_index(self, df: pd.DataFrame, reset: bool = True) -> None:
        """从 DataFrame 构建或更新元数据索引。"""
        required_cols = {"product_id", "price", "rating", "brand"}
        missing = required_cols - set(df.columns)
        if missing:
            raise ValueError(f"DataFrame 缺少必要元数据列: {sorted(missing)}")

        if reset:
            self.clear()

        for row in df.itertuples(index=False):
            self.upsert_item(
                product_id=row.product_id,
                price=row.price,
                rating=row.rating,
                brand=row.brand,
            )

    @staticmethod
    def _range_query_sorted_pair(
        sorted_pairs: SortedList,
        min_val: Optional[float] = None,
        max_val: Optional[float] = None,
    ) -> List[int]:
        """
        对形如 (metric, product_id) 的 SortedList 执行闭区间查询，
        不依赖 product_id 的正负或上下界假设。
        """
        if not sorted_pairs:
            return []

        if min_val is not None and max_val is not None and float(min_val) > float(max_val):
            raise ValueError("区间下限不能大于上限")

        # 最低满足 >= min_val 的起始位置
        if min_val is not None:
            left_idx = sorted_pairs.bisect_left((float(min_val), float("-inf")))
        else:
            left_idx = 0

        # 最高满足 <= max_val 的结束位置
        if max_val is not None:
            right_idx = sorted_pairs.bisect_right((float(max_val), float("inf")))
        else:
            right_idx = len(sorted_pairs)

        matched_ids = {sorted_pairs[i][1] for i in range(left_idx, right_idx)}
        return sorted(matched_ids)

    def query_by_price(
        self,
        min_price: Optional[float] = None,
        max_price: Optional[float] = None,
    ) -> List[int]:
        """按价格闭区间查询 product_id。"""
        return self._range_query_sorted_pair(self.price_index, min_price, max_price)

    def query_by_rating(
        self,
        min_rating: Optional[float] = None,
        max_rating: Optional[float] = None,
    ) -> List[int]:
        """按评分闭区间查询 product_id。"""
        return self._range_query_sorted_pair(self.rating_index, min_rating, max_rating)

    def query_by_brand(self, brand: str) -> List[int]:
        """按品牌精确匹配查询 product_id。"""
        brand_key = str(brand).strip()
        brand_ids = self.brand_index.get(brand_key)
        return list(brand_ids) if brand_ids else []

    def query_combined(
        self,
        price_range: Optional[Tuple[Optional[float], Optional[float]]] = None,
        rating_range: Optional[Tuple[Optional[float], Optional[float]]] = None,
        brands: Optional[Iterable[str]] = None,
    ) -> List[int]:
        """多条件交集查询，返回同时满足所有指定条件的有序 product_id 列表。"""
        candidate_sets: List[Set[int]] = []

        if price_range is not None:
            min_p, max_p = price_range
            candidate_sets.append(set(self.query_by_price(min_p, max_p)))

        if rating_range is not None:
            min_r, max_r = rating_range
            candidate_sets.append(set(self.query_by_rating(min_r, max_r)))

        if brands is not None:
            brand_union: Set[int] = set()
            for b in brands:
                brand_union.update(self.query_by_brand(b))
            candidate_sets.append(brand_union)

        if not candidate_sets:
            return sorted(self._records.keys())

        intersected = set.intersection(*candidate_sets)
        return sorted(intersected)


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

    print("价格在 800 到 1200 之间的商品ID:", index.query_by_price(800, 1200))
    print("评分高于等于 4.5 的商品ID:", index.query_by_rating(4.5))
    print("品牌为 BrandA 的商品ID:", index.query_by_brand("BrandA"))
    print(
        "组合条件（价格 700~1300，评分 >= 4.2，品牌 BrandA/BrandB）:",
        index.query_combined(
            price_range=(700, 1300),
            rating_range=(4.2, None),
            brands=["BrandA", "BrandB"],
        ),
    )

    # 演示增量更新与删除
    index.upsert_item(product_id=1, price=850, rating=4.6, brand="BrandA")
    print("更新商品1评分后，评分 >= 4.5 的商品ID:", index.query_by_rating(4.5))
    index.remove_item(product_id=2)
    print("删除商品2后，价格在 800 到 1200 之间的商品ID:", index.query_by_price(800, 1200))
