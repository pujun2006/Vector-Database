import heapq
import math
from dataclasses import dataclass
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


@dataclass(frozen=True)
class MultimodalItem:
    item_id: int
    modality: str  # "text" 或 "image"
    label: str


def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    """余弦距离（1 - 余弦相似度），范围约 [0, 2]，越小越相似。"""
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na < 1e-12 or nb < 1e-12:
        return 1.0
    sim = float(np.dot(a, b) / (na * nb))
    return max(0.0, min(2.0, 1.0 - sim))


def build_aligned_multimodal_data(
    documents: list[str],
    num_images: int = 10,
    shared_dim: int = 12,
    seed: int = 42,
) -> tuple[np.ndarray, list[MultimodalItem], np.ndarray, np.ndarray]:
    """
    将文本特征与图像特征投影/生成到同一 shared_dim 维归一化空间，
    便于演示单模态检索与跨模态近似检索。
    """
    rng = np.random.default_rng(seed)

    # 1. 文本 TF-IDF + SVD，再映射到 shared_dim 维共享空间并 L2 归一化
    tfidf = TfidfVectorizer(max_features=200)
    tfidf_mat = tfidf.fit_transform(documents)
    max_svd_dim = max(1, min(tfidf_mat.shape[0] - 1, tfidf_mat.shape[1], 8))
    svd = TruncatedSVD(n_components=max_svd_dim, random_state=seed)
    text_low = svd.fit_transform(tfidf_mat)
    proj_mat = rng.standard_normal((text_low.shape[1], shared_dim))
    text_vecs = normalize(text_low @ proj_mat, norm="l2")

    # 2. 生成零均值 L2 归一化的图像嵌入向量（实际工程可替换为 CLIP / ViT 特征）
    raw_img = rng.standard_normal((num_images, shared_dim))
    img_vecs = normalize(raw_img, norm="l2")

    # 3. 合并为统一多模态向量库（前 len(documents) 为文本，后 num_images 为图像）
    all_vecs = np.vstack([text_vecs, img_vecs])
    items: list[MultimodalItem] = []
    for i, doc in enumerate(documents):
        items.append(MultimodalItem(item_id=i, modality="text", label=doc))
    for j in range(num_images):
        items.append(MultimodalItem(item_id=len(documents) + j, modality="image", label=f"Image_{j:02d}"))

    return all_vecs, items, text_vecs, img_vecs


class CosineLSH:
    """多表随机超平面 LSH，用于快速分桶粗筛候选索引。"""

    def __init__(self, dimensions: int, num_hashes: int = 4, num_tables: int = 5, seed: int = 42) -> None:
        if not (1 <= num_hashes <= 62):
            raise ValueError("num_hashes 必须在 1 到 62 之间")
        self.dimensions = dimensions
        self.num_hashes = num_hashes
        self.num_tables = num_tables

        rng = np.random.default_rng(seed)
        self.planes = rng.standard_normal((num_tables, num_hashes, dimensions))
        self.bit_weights = 1 << np.arange(num_hashes, dtype=np.int64)
        self.tables: list[dict[int, list[int]]] = [{} for _ in range(num_tables)]
        self.vectors: np.ndarray | None = None

    def _hash_single(self, vector: np.ndarray, table_idx: int) -> int:
        proj = self.planes[table_idx] @ vector
        bits = (proj > 0.0).astype(np.int64)
        return int(bits @ self.bit_weights)

    def fit(self, vectors: np.ndarray) -> None:
        mat = normalize(np.asarray(vectors, dtype=np.float64), norm="l2")
        self.vectors = mat
        self.tables = [{} for _ in range(self.num_tables)]

        for t in range(self.num_tables):
            proj = mat @ self.planes[t].T
            bits = (proj > 0.0).astype(np.int64)
            bucket_ids = (bits @ self.bit_weights).tolist()
            table = self.tables[t]
            for idx, b_id in enumerate(bucket_ids):
                table.setdefault(b_id, []).append(idx)

    def query_candidates(self, query_vector: np.ndarray, allowed_indices: set[int] | None = None) -> list[int]:
        if self.vectors is None:
            raise RuntimeError("请先调用 fit()")
        q = np.asarray(query_vector, dtype=np.float64)
        q_norm = np.linalg.norm(q)
        q_unit = q / q_norm if q_norm > 1e-12 else q

        matched: set[int] = set()
        for t in range(self.num_tables):
            b_id = self._hash_single(q_unit, t)
            for idx in self.tables[t].get(b_id, ()):
                if allowed_indices is None or idx in allowed_indices:
                    matched.add(idx)
        return sorted(matched)


class CosineHNSW:
    """基于余弦距离的分层可导航小世界图索引，支持全图或子集候选精搜。"""

    def __init__(self, m: int = 6, ef_search: int = 24, seed: int = 42) -> None:
        self.m = m
        self.ef_search = ef_search
        self.rng = np.random.default_rng(seed)
        self.m_l = 1.0 / math.log(max(m, 2))

        self.vectors: np.ndarray | None = None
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
        allowed_set: set[int] | None = None,
    ) -> list[tuple[float, int]]:
        assert self.vectors is not None
        graph = self.graphs[layer_id]

        visited: set[int] = {entry_id}
        d0 = cosine_distance(query, self.vectors[entry_id])
        candidates: list[tuple[float, int]] = [(d0, entry_id)]
        # results 存 (-dist, node_id)，当传入 allowed_set 时仅将允许的节点纳入最终候选结果
        results: list[tuple[float, int]] = []
        if allowed_set is None or entry_id in allowed_set:
            results.append((-d0, entry_id))

        while candidates:
            dist_c, curr_id = heapq.heappop(candidates)
            if len(results) >= ef and dist_c > -results[0][0]:
                break

            for nb_id in graph.get(curr_id, ()):
                if nb_id in visited:
                    continue
                visited.add(nb_id)
                d_nb = cosine_distance(query, self.vectors[nb_id])

                # 始终允许图导航向更近区域移动
                if not results or len(results) < ef or d_nb < -results[0][0]:
                    heapq.heappush(candidates, (d_nb, nb_id))

                if allowed_set is None or nb_id in allowed_set:
                    if len(results) < ef:
                        heapq.heappush(results, (-d_nb, nb_id))
                    elif d_nb < -results[0][0]:
                        heapq.heappop(results)
                        heapq.heappush(results, (-d_nb, nb_id))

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

    def build(self, vectors: np.ndarray) -> None:
        arr = normalize(np.asarray(vectors, dtype=np.float64), norm="l2")
        self.vectors = arr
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
                    if nearest:
                        curr_entry = nearest[0][1]

            upper = min(level, self.max_layer)
            for l_id in range(upper, -1, -1):
                if curr_entry not in self.graphs[l_id]:
                    layer_nodes = list(self.graphs[l_id].keys())
                    curr_entry = min(layer_nodes, key=lambda nid: cosine_distance(arr[idx], arr[nid]))
                found = self._search_layer(arr[idx], curr_entry, ef=self.m, layer_id=l_id)
                for _, nb_id in found[: self.m]:
                    if nb_id != idx:
                        self._connect_bidirectionally(idx, nb_id, l_id)
                if found:
                    curr_entry = found[0][1]

            if level > self.max_layer:
                self.max_layer = level
                self.entry_point = idx

    def search_top_k(
        self,
        query_vector: np.ndarray,
        top_k: int = 5,
        allowed_set: set[int] | None = None,
        ef_search: int | None = None,
    ) -> list[tuple[int, float]]:
        if self.vectors is None or self.entry_point is None:
            raise RuntimeError("请先调用 build()")

        q = np.asarray(query_vector, dtype=np.float64)
        ef = self.ef_search if ef_search is None else max(ef_search, top_k)
        curr_entry = self.entry_point

        for l_id in range(self.max_layer, 0, -1):
            if curr_entry in self.graphs[l_id]:
                nearest = self._search_layer(q, curr_entry, ef=1, layer_id=l_id)
                if nearest:
                    curr_entry = nearest[0][1]

        bottom_hits = self._search_layer(q, curr_entry, ef=ef, layer_id=0, allowed_set=allowed_set)
        return [(nid, round(1.0 - dist, 4)) for dist, nid in bottom_hits[:top_k]]


class HybridMultimodalRetriever:
    """结合 LSH 分桶粗筛与 HNSW 分层图精搜的多模态检索器。"""

    def __init__(self, lsh: CosineLSH, hnsw: CosineHNSW, items: list[MultimodalItem]) -> None:
        self.lsh = lsh
        self.hnsw = hnsw
        self.items = items

    def retrieve(
        self,
        query_vector: np.ndarray,
        top_k: int = 5,
        target_modality: str | None = None,
        fallback_if_lsh_empty: bool = True,
    ) -> tuple[list[tuple[MultimodalItem, float]], int]:
        allowed_indices: set[int] | None = None
        if target_modality is not None:
            allowed_indices = {
                it.item_id for it in self.items if it.modality == target_modality
            }

        lsh_cands = self.lsh.query_candidates(query_vector, allowed_indices=allowed_indices)
        if not lsh_cands and fallback_if_lsh_empty:
            effective_allowed = allowed_indices
        elif not lsh_cands:
            return [], 0
        else:
            effective_allowed = set(lsh_cands)

        hnsw_hits = self.hnsw.search_top_k(
            query_vector=query_vector,
            top_k=top_k,
            allowed_set=effective_allowed,
            ef_search=max(self.hnsw.ef_search, top_k * 3),
        )
        results = [(self.items[nid], sim) for nid, sim in hnsw_hits]
        return results, len(effective_allowed)


if __name__ == "__main__":
    documents = [
        "apple banana orange fruit",
        "cat dog elephant pet",
        "car bus train subway",
        "coffee tea water drink",
        "python java cplusplus code",
        "rose lily tulip flower",
        "sun moon stars sky",
        "pen pencil eraser stationery",
        "chair table desk furniture",
        "lamp fan bulb lighting",
    ]
    shared_dim = 12
    all_vecs, items, text_vecs, img_vecs = build_aligned_multimodal_data(
        documents=documents,
        num_images=10,
        shared_dim=shared_dim,
        seed=42,
    )

    lsh = CosineLSH(dimensions=shared_dim, num_hashes=3, num_tables=6, seed=42)
    lsh.fit(all_vecs)

    hnsw = CosineHNSW(m=6, ef_search=24, seed=42)
    hnsw.build(all_vecs)

    retriever = HybridMultimodalRetriever(lsh=lsh, hnsw=hnsw, items=items)

    # 1. 文本查文本
    text_hits, text_cand_n = retriever.retrieve(text_vecs[2], top_k=5, target_modality="text")
    print(f"=== 文本检索（候选规模: {text_cand_n}）===")
    for rank, (it, sim) in enumerate(text_hits, start=1):
        print(f"  Top {rank}: [{it.modality}] ID={it.item_id} | 相似度={sim:.4f} | 标签={it.label}")

    # 2. 图像查图像
    img_hits, img_cand_n = retriever.retrieve(img_vecs[4], top_k=5, target_modality="image")
    print(f"\n=== 图像检索（候选规模: {img_cand_n}）===")
    for rank, (it, sim) in enumerate(img_hits, start=1):
        print(f"  Top {rank}: [{it.modality}] ID={it.item_id} | 相似度={sim:.4f} | 标签={it.label}")

    # 3. 跨模态检索（以文本向量检索图像模态候选）
    cross_hits, cross_cand_n = retriever.retrieve(text_vecs[2], top_k=5, target_modality="image")
    print(f"\n=== 跨模态检索：文本 -> 图像（候选规模: {cross_cand_n}）===")
    for rank, (it, sim) in enumerate(cross_hits, start=1):
        print(f"  Top {rank}: [{it.modality}] ID={it.item_id} | 相似度={sim:.4f} | 标签={it.label}")
