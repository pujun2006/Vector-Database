import numpy as np
import faiss
from sklearn.cluster import KMeans


class DynamicShardManager:
    """支持全局 ID 映射、多分片 Top-K 归并以及动态拆分/合并/重平衡的分片管理器。"""

    def __init__(self, dimension: int, max_shard_size: int = 3500, min_shard_size: int = 800, seed: int = 42):
        self.dimension = dimension
        self.max_shard_size = max_shard_size
        self.min_shard_size = min_shard_size
        self.seed = seed

        # 保存每个分片的原始向量与全局 ID，便于动态拆分、合并和重建索引
        # shard_id -> {"vectors": np.ndarray, "ids": np.ndarray, "index": faiss.IndexIDMap}
        self.shards: dict[int, dict[str, np.ndarray | faiss.Index]] = {}
        self._next_shard_id = 0

    def _build_index(self, vectors: np.ndarray, ids: np.ndarray) -> faiss.IndexIDMap:
        """构建带全局 ID 映射的精确 L2 索引。"""
        base_index = faiss.IndexFlatL2(self.dimension)
        id_index = faiss.IndexIDMap(base_index)
        if len(vectors) > 0:
            vecs_f32 = np.ascontiguousarray(vectors, dtype=np.float32)
            ids_i64 = np.ascontiguousarray(ids, dtype=np.int64)
            id_index.add_with_ids(vecs_f32, ids_i64)
        return id_index

    def _register_shard(self, vectors: np.ndarray, ids: np.ndarray) -> int:
        shard_id = self._next_shard_id
        self._next_shard_id += 1
        self.shards[shard_id] = {
            "vectors": np.ascontiguousarray(vectors, dtype=np.float32),
            "ids": np.ascontiguousarray(ids, dtype=np.int64),
            "index": self._build_index(vectors, ids),
        }
        return shard_id

    def init_shards(self, data: np.ndarray, num_shards: int) -> None:
        """初始分片：基于 KMeans 聚类划分，同时保留全局索引 ID。"""
        data_f32 = np.ascontiguousarray(data, dtype=np.float32)
        global_ids = np.arange(len(data_f32), dtype=np.int64)

        kmeans = KMeans(n_clusters=num_shards, random_state=self.seed, n_init=10)
        labels = kmeans.fit_predict(data_f32)

        self.shards.clear()
        self._next_shard_id = 0
        for cluster_id in range(num_shards):
            mask = labels == cluster_id
            self._register_shard(data_f32[mask], global_ids[mask])

    def split_shard(self, shard_id: int, num_parts: int = 2) -> list[int]:
        """动态拆分单个分片为 num_parts 个子分片。"""
        if shard_id not in self.shards:
            raise KeyError(f"分片 {shard_id} 不存在")
        shard = self.shards[shard_id]
        vectors = shard["vectors"]
        ids = shard["ids"]

        if len(vectors) < num_parts:
            raise ValueError(f"分片 {shard_id} 样本数 ({len(vectors)}) 不足拆分 {num_parts} 份")

        kmeans = KMeans(n_clusters=num_parts, random_state=self.seed, n_init=10)
        sub_labels = kmeans.fit_predict(vectors)

        del self.shards[shard_id]
        created_ids = []
        for part_id in range(num_parts):
            mask = sub_labels == part_id
            created_ids.append(self._register_shard(vectors[mask], ids[mask]))
        return created_ids

    def merge_shards(self, shard_ids: list[int]) -> int:
        """动态合并多个分片为一个新分片。"""
        if len(shard_ids) < 2:
            raise ValueError("至少需要 2 个分片才能合并")
        for sid in shard_ids:
            if sid not in self.shards:
                raise KeyError(f"分片 {sid} 不存在")

        merged_vecs = np.concatenate([self.shards[sid]["vectors"] for sid in shard_ids], axis=0)
        merged_ids = np.concatenate([self.shards[sid]["ids"] for sid in shard_ids], axis=0)

        for sid in shard_ids:
            del self.shards[sid]

        return self._register_shard(merged_vecs, merged_ids)

    def rebalance(self) -> None:
        """根据容量阈值自动动态调整：过大分片拆分，过小分片两两合并。"""
        # 1. 拆分超过 max_shard_size 的分片
        oversized = [sid for sid, s in self.shards.items() if len(s["vectors"]) > self.max_shard_size]
        for sid in oversized:
            if sid in self.shards:
                self.split_shard(sid, num_parts=2)

        # 2. 合并低于 min_shard_size 的小分片
        while True:
            undersized = sorted(
                [sid for sid, s in self.shards.items() if len(s["vectors"]) < self.min_shard_size],
                key=lambda x: len(self.shards[x]["vectors"]),
            )
            if len(undersized) < 2:
                break
            self.merge_shards([undersized[0], undersized[1]])

    def search(self, query_vector: np.ndarray, k: int = 5) -> list[tuple[int, float]]:
        """并行/遍历所有分片检索 Top-K 并全局归并，返回 (全局ID, L2距离平方)。"""
        query_f32 = np.ascontiguousarray(query_vector, dtype=np.float32)
        candidates: list[tuple[float, int]] = []

        for shard in self.shards.values():
            index = shard["index"]
            if index.ntotal == 0:
                continue
            cur_k = min(k, index.ntotal)
            distances, indices = index.search(query_f32, cur_k)
            for dist, global_id in zip(distances[0], indices[0]):
                if global_id != -1:
                    candidates.append((float(dist), int(global_id)))

        candidates.sort(key=lambda item: item[0])
        return [(global_id, dist) for dist, global_id in candidates[:k]]

    def summary(self) -> dict[int, int]:
        """返回各分片当前包含的向量数量。"""
        return {sid: len(s["vectors"]) for sid, s in sorted(self.shards.items())}


def main() -> None:
    rng = np.random.default_rng(42)
    dimension = 128
    num_vectors = 10000
    k = 5

    data = rng.random((num_vectors, dimension), dtype=np.float32)
    query_vector = rng.random((1, dimension), dtype=np.float32)

    # 1. 初始分片
    manager = DynamicShardManager(
        dimension=dimension,
        max_shard_size=2600,
        min_shard_size=1200,
        seed=42,
    )
    manager.init_shards(data, num_shards=5)
    print("初始分片分布:", manager.summary())
    print("初始检索 Top-5 (全局ID, L2距离平方):", manager.search(query_vector, k=k))

    # 2. 显式动态拆分最大分片
    largest_sid = max(manager.summary(), key=manager.summary().get)
    split_ids = manager.split_shard(largest_sid, num_parts=2)
    print(f"\n拆分分片 {largest_sid} -> {split_ids}")
    print("拆分后分片分布:", manager.summary())

    # 3. 显式动态合并两个分片
    shard_ids_now = list(manager.summary().keys())
    merged_id = manager.merge_shards(shard_ids_now[:2])
    print(f"\n合并分片 {shard_ids_now[:2]} -> 新分片 {merged_id}")
    print("合并后分片分布:", manager.summary())

    # 4. 自动重平衡（rebalance）并校验检索结果稳定性
    manager.rebalance()
    print("\n自动 rebalance 后分片分布:", manager.summary())
    print("动态调整后检索 Top-5 (全局ID, L2距离平方):", manager.search(query_vector, k=k))


if __name__ == "__main__":
    main()
