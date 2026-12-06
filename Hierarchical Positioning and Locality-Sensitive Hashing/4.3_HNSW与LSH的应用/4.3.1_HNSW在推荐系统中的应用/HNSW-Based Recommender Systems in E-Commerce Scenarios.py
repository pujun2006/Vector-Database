import heapq
import math
import time
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class ProductItem:
    item_id: int
    category: str
    price: float
    in_stock: bool


def generate_ecommerce_data(
    num_items: int = 500,
    dimensions: int = 32,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, list[ProductItem]]:
    """生成零均值商品特征向量、用户兴趣向量及电商商品元数据。"""
    rng = np.random.default_rng(seed)
    item_vectors = rng.standard_normal((num_items, dimensions))
    user_vector = rng.standard_normal(dimensions)

    categories = ["electronics", "fashion", "home", "sports", "beauty"]
    items: list[ProductItem] = []
    for i in range(num_items):
        cat = categories[int(rng.integers(0, len(categories)))]
        price = round(float(rng.uniform(19.0, 1999.0)), 2)
        in_stock = bool(rng.random() > 0.1)
        items.append(ProductItem(item_id=i, category=cat, price=price, in_stock=in_stock))

    return item_vectors, user_vector, items


def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    """余弦距离（1 - 余弦相似度），范围约 [0, 2]，越小越相似。"""
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na < 1e-12 or nb < 1e-12:
        return 1.0
    sim = float(np.dot(a, b) / (na * nb))
    return max(0.0, min(2.0, 1.0 - sim))


class EcommerceHNSWIndex:
    """面向电商商品召回的 HNSW 图索引（支持余弦距离与元数据过滤）。"""

    def __init__(self, m: int = 8, ef_search: int = 32, seed: int = 42) -> None:
        self.m = m
        self.ef_search = ef_search
        self.rng = np.random.default_rng(seed)
        self.m_l = 1.0 / math.log(max(m, 2))

        self.vectors: np.ndarray | None = None
        self.items: list[ProductItem] = []
        self.entry_point: int | None = None
        self.max_layer: int = -1
        self.graphs: list[dict[int, list[int]]] = []

    def _sample_level(self) -> int:
        u = max(float(self.rng.random()), 1e-12)
        return int(-math.log(u) * self.m_l)

    def _ensure_layers(self, top_layer: int) -> None:
        while len(self.graphs) <= top_layer:
            self.graphs.append({})

    def _search_layer(
        self,
        query: np.ndarray,
        entry_id: int,
        ef: int,
        layer_id: int,
    ) -> list[tuple[float, int]]:
        """在指定层执行候选队列搜索，返回升序 [(距离, 节点ID), ...]。"""
        assert self.vectors is not None
        graph = self.graphs[layer_id]

        visited: set[int] = {entry_id}
        d0 = cosine_distance(query, self.vectors[entry_id])
        candidates: list[tuple[float, int]] = [(d0, entry_id)]
        results: list[tuple[float, int]] = [(-d0, entry_id)]

        while candidates:
            dist_c, curr_id = heapq.heappop(candidates)
            worst_dist = -results[0][0]
            if dist_c > worst_dist and len(results) >= ef:
                break

            for nb_id in graph.get(curr_id, ()):
                if nb_id in visited:
                    continue
                visited.add(nb_id)
                d_nb = cosine_distance(query, self.vectors[nb_id])
                worst_dist = -results[0][0]
                if len(results) < ef or d_nb < worst_dist:
                    heapq.heappush(candidates, (d_nb, nb_id))
                    heapq.heappush(results, (-d_nb, nb_id))
                    if len(results) > ef:
                        heapq.heappop(results)

        return sorted(((-neg_d, nid) for neg_d, nid in results), key=lambda x: x[0])

    def _connect_bidirectionally(self, src: int, dst: int, layer_id: int) -> None:
        assert self.vectors is not None
        graph = self.graphs[layer_id]
        for u, v in ((src, dst), (dst, src)):
            nbrs = graph.setdefault(u, [])
            if v not in nbrs:
                nbrs.append(v)
            if len(nbrs) > self.m:
                u_vec = self.vectors[u]
                nbrs_sorted = sorted(nbrs, key=lambda nid: cosine_distance(u_vec, self.vectors[nid]))
                graph[u] = nbrs_sorted[: self.m]

    def build(self, vectors: np.ndarray, items: list[ProductItem]) -> None:
        """构建分层小世界图索引。"""
        arr = np.asarray(vectors, dtype=np.float64)
        if len(arr) != len(items):
            raise ValueError("向量数量与商品元数据数量不一致")

        self.vectors = arr
        self.items = items
        self.entry_point = None
        self.max_layer = -1
        self.graphs = []

        for idx in range(len(arr)):
            level = self._sample_level()
            self._ensure_layers(level)
            for l_id in range(level + 1):
                self.graphs[l_id].setdefault(idx, [])

            if self.entry_point is None:
                self.entry_point = idx
                self.max_layer = level
                continue

            curr_entry = self.entry_point
            for l_id in range(self.max_layer, level, -1):
                if curr_entry in self.graphs[l_id]:
                    nearest = self._search_layer(arr[idx], curr_entry, ef=1, layer_id=l_id)
                    curr_entry = nearest[0][1]

            upper = min(level, self.max_layer)
            for l_id in range(upper, -1, -1):
                if curr_entry not in self.graphs[l_id]:
                    layer_nodes = list(self.graphs[l_id].keys())
                    curr_entry = min(
                        layer_nodes,
                        key=lambda nid: cosine_distance(arr[idx], arr[nid]),
                    )
                found = self._search_layer(arr[idx], curr_entry, ef=self.m, layer_id=l_id)
                for _, nb_id in found[: self.m]:
                    if nb_id != idx:
                        self._connect_bidirectionally(idx, nb_id, l_id)
                if found:
                    curr_entry = found[0][1]

            if level > self.max_layer:
                self.max_layer = level
                self.entry_point = idx

    def _pass_filter(
        self,
        item: ProductItem,
        category: str | None = None,
        max_price: float | None = None,
        only_in_stock: bool = True,
    ) -> bool:
        if only_in_stock and not item.in_stock:
            return False
        if category is not None and item.category != category:
            return False
        if max_price is not None and item.price > max_price:
            return False
        return True

    def search_candidates(
        self,
        query_vector: np.ndarray,
        top_k: int = 5,
        ef_search: int | None = None,
        category: str | None = None,
        max_price: float | None = None,
        only_in_stock: bool = True,
    ) -> list[tuple[ProductItem, float]]:
        """利用分层图检索候选商品，并应用业务过滤与余弦相似度排序。"""
        if self.vectors is None or self.entry_point is None:
            raise RuntimeError("请先调用 build() 构建索引")

        q = np.asarray(query_vector, dtype=np.float64)
        # 过滤场景下适度扩大底层候选宽度，降低被过滤后不足 top_k 的风险
        base_ef = self.ef_search if ef_search is None else ef_search
        ef = max(base_ef, top_k * 4 if (category or max_price is not None) else top_k)

        curr_entry = self.entry_point
        for l_id in range(self.max_layer, 0, -1):
            if curr_entry in self.graphs[l_id]:
                nearest = self._search_layer(q, curr_entry, ef=1, layer_id=l_id)
                curr_entry = nearest[0][1]

        bottom_candidates = self._search_layer(q, curr_entry, ef=ef, layer_id=0)
        filtered: list[tuple[ProductItem, float]] = []
        for dist, nid in bottom_candidates:
            item = self.items[nid]
            if self._pass_filter(item, category=category, max_price=max_price, only_in_stock=only_in_stock):
                sim = round(1.0 - dist, 6)
                filtered.append((item, sim))
            if len(filtered) >= top_k:
                break

        return filtered


def recommend_products(
    user_vector: np.ndarray,
    index: EcommerceHNSWIndex,
    top_k: int = 5,
    category: str | None = None,
    max_price: float | None = None,
) -> list[dict[str, object]]:
    """生成面向电商业务展示的推荐商品列表。"""
    hits = index.search_candidates(
        user_vector,
        top_k=top_k,
        category=category,
        max_price=max_price,
        only_in_stock=True,
    )
    return [
        {
            "item_id": item.item_id,
            "category": item.category,
            "price": item.price,
            "similarity": sim,
        }
        for item, sim in hits
    ]


if __name__ == "__main__":
    item_vectors, user_vector, items = generate_ecommerce_data(num_items=500, dimensions=32, seed=42)
    index = EcommerceHNSWIndex(m=8, ef_search=32, seed=42)

    t0 = time.perf_counter()
    index.build(item_vectors, items)
    build_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    recs = recommend_products(user_vector, index, top_k=5, category="electronics", max_price=1200.0)
    query_ms = (time.perf_counter() - t1) * 1000.0

    # 计算满足同一过滤条件的精确 Top-5 召回率
    valid_indices = [
        i for i, it in enumerate(items)
        if it.in_stock and it.category == "electronics" and it.price <= 1200.0
    ]
    norms = np.linalg.norm(item_vectors, axis=1)
    u_norm = np.linalg.norm(user_vector)
    all_sims = (item_vectors @ user_vector) / np.maximum(norms * u_norm, 1e-12)
    exact_top5 = sorted(valid_indices, key=lambda i: float(all_sims[i]), reverse=True)[:5]
    recall_at_5 = len({r["item_id"] for r in recs} & set(exact_top5)) / max(len(exact_top5), 1)

    print(f"建图耗时: {build_ms:.2f} ms | 查询耗时: {query_ms:.3f} ms | 过滤后 Recall@5: {recall_at_5:.2f}")
    print("推荐商品结果:")
    for rank, row in enumerate(recs, start=1):
        print(
            f"  Top {rank}: 商品ID={row['item_id']} | 类目={row['category']} | "
            f"价格={row['price']} | 余弦相似度={row['similarity']}"
        )
