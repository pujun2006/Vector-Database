from concurrent.futures import ThreadPoolExecutor, as_completed
import math
import re
import threading
from typing import Any, Dict, List, Optional, Tuple
import faiss
from flask import Flask, jsonify, request
import numpy as np


def encode_semantic_vectors(texts: List[str], dim: int = 128, seed: int = 42) -> np.ndarray:
    """
    构造带语义聚类的归一化向量（演示用）。
    生产环境中应替换为 BGE / E5 / Sentence-Transformers 等真实 Embedding 模型推理。
    """
    rng = np.random.default_rng(seed)
    anchors = {
        "向量": rng.normal(loc=1.0, scale=0.08, size=dim),
        "检索": rng.normal(loc=0.9, scale=0.08, size=dim),
        "语义": rng.normal(loc=0.95, scale=0.08, size=dim),
        "分布式": rng.normal(loc=-0.7, scale=0.08, size=dim),
        "分片": rng.normal(loc=-0.6, scale=0.08, size=dim),
        "美食": rng.normal(loc=0.2, scale=0.08, size=dim),
    }

    mat = np.zeros((len(texts), dim), dtype="float32")
    for idx, text in enumerate(texts):
        tokens = [t.lower() for t in re.findall(r"[\w\u4e00-\u9fff]+", text)]
        vec = rng.normal(scale=0.05, size=dim)
        for tok in tokens:
            if tok in anchors:
                vec = vec + anchors[tok]
            else:
                # 确定性词元扰动，保证相同词元在不同调用中具有稳定语义方向
                tok_seed = abs(hash(tok)) % (2**31 - 1)
                tok_rng = np.random.default_rng(tok_seed)
                vec = vec + 0.15 * tok_rng.normal(size=dim)

        norm = np.linalg.norm(vec)
        mat[idx] = (vec / norm).astype("float32") if norm > 1e-12 else vec.astype("float32")
    return mat


class ShardNode:
    """单个逻辑分片节点：维护独立索引、全局 ID 映射与文本元数据。"""

    def __init__(self, shard_id: int, dimension: int, metric: str = "IP") -> None:
        self.shard_id = shard_id
        self.dimension = dimension
        self.metric = metric
        if metric == "IP":
            self.index = faiss.IndexFlatIP(dimension)
        elif metric == "L2":
            self.index = faiss.IndexFlatL2(dimension)
        else:
            raise ValueError(f"Unsupported metric: {metric}")

        # 局部行号 -> 全局记录信息
        self.records: List[Dict[str, Any]] = []
        self._write_lock = threading.Lock()

    def add_items(self, vectors: np.ndarray, items: List[Dict[str, Any]]) -> int:
        if len(vectors) != len(items):
            raise ValueError("vectors 与 items 长度必须一致")
        if len(vectors) == 0:
            return 0

        vecs = np.ascontiguousarray(vectors, dtype="float32")
        with self._write_lock:
            self.index.add(vecs)
            self.records.extend(items)
        return len(items)

    def search_shard(self, query_vectors: np.ndarray, top_k: int) -> List[List[Dict[str, Any]]]:
        """对单分片执行检索，并将局部行号转换为全局记录信息。"""
        if self.index.ntotal == 0 or len(query_vectors) == 0:
            return [[] for _ in range(len(query_vectors))]

        k = min(top_k, self.index.ntotal)
        q_vecs = np.ascontiguousarray(query_vectors, dtype="float32")
        distances, local_indices = self.index.search(q_vecs, k)

        per_query_hits: List[List[Dict[str, Any]]] = []
        for q_dist_row, q_idx_row in zip(distances, indices_to_iter(local_indices)):
            hits: List[Dict[str, Any]] = []
            for dist, loc_idx in zip(q_dist_row.tolist(), q_idx_row):
                if loc_idx < 0 or loc_idx >= len(self.records):
                    continue
                rec = self.records[loc_idx]
                hits.append(
                    {
                        "doc_id": rec["doc_id"],
                        "text": rec["text"],
                        "shard_id": self.shard_id,
                        "score": float(dist),
                    }
                )
            per_query_hits.append(hits)
        return per_query_hits


def indices_to_iter(arr: np.ndarray) -> List[List[int]]:
    return [row.tolist() for row in arr]


class DistributedSemanticCluster:
    """协调器：负责按路由键分片写入、并行 Scatter 检索与全局 Gather 归并。"""

    def __init__(self, num_shards: int = 4, dimension: int = 128, metric: str = "IP") -> None:
        if num_shards <= 0:
            raise ValueError("num_shards 必须大于 0")
        self.num_shards = num_shards
        self.dimension = dimension
        self.metric = metric
        self.shards: Dict[int, ShardNode] = {
            i: ShardNode(shard_id=i, dimension=dimension, metric=metric)
            for i in range(num_shards)
        }
        self._next_seq = 0
        self._seq_lock = threading.Lock()

    def _allocate_doc_id(self) -> str:
        with self._seq_lock:
            self._next_seq += 1
            return f"doc_{self._next_seq:06d}"

    def _route_shard(self, key: str) -> int:
        # 稳定哈希分片路由
        digest = sum((idx + 1) * ord(ch) for idx, ch in enumerate(key))
        return digest % self.num_shards

    def ingest_texts(self, texts: List[str], vectors: np.ndarray) -> int:
        """将文本与语义向量按路由键分发到各分片节点。"""
        bucket_vecs: Dict[int, List[np.ndarray]] = {i: [] for i in range(self.num_shards)}
        bucket_items: Dict[int, List[Dict[str, Any]]] = {i: [] for i in range(self.num_shards)}

        for text, vec in zip(texts, vectors):
            doc_id = self._allocate_doc_id()
            shard_id = self._route_shard(doc_id)
            bucket_vecs[shard_id].append(vec)
            bucket_items[shard_id].append({"doc_id": doc_id, "text": text})

        total_added = 0
        for shard_id in range(self.num_shards):
            if bucket_items[shard_id]:
                stacked = np.vstack(bucket_vecs[shard_id])
                total_added += self.shards[shard_id].add_items(stacked, bucket_items[shard_id])
        return total_added

    def scatter_gather_search(
        self,
        query_vectors: np.ndarray,
        top_k: int = 5,
        timeout: float = 5.0,
    ) -> List[List[Dict[str, Any]]]:
        """并行向所有分片分发查询（Scatter），并按每条查询独立归并 Top-K（Gather）。"""
        num_queries = len(query_vectors)
        if num_queries == 0:
            return []

        merged_per_query: List[List[Dict[str, Any]]] = [[] for _ in range(num_queries)]
        reverse_sort = self.metric == "IP"  # 内积分数越高越相似，L2 距离越小越近

        with ThreadPoolExecutor(max_workers=self.num_shards) as pool:
            future_to_shard = {
                pool.submit(shard.search_shard, query_vectors, top_k): shard_id
                for shard_id, shard in self.shards.items()
            }
            for future in as_completed(future_to_shard, timeout=timeout):
                shard_hits_all_q = future.result()
                for q_idx, hits in enumerate(shard_hits_all_q):
                    merged_per_query[q_idx].extend(hits)

        final_results: List[List[Dict[str, Any]]] = []
        for q_hits in merged_per_query:
            ranked = sorted(q_hits, key=lambda x: x["score"], reverse=reverse_sort)[:top_k]
            final_results.append(ranked)
        return final_results


def create_app(cluster: DistributedSemanticCluster) -> Flask:
    app = Flask(__name__)

    @app.route("/health", methods=["GET"])
    def health():
        return jsonify({"status": "ok", "shards": cluster.num_shards}), 200

    @app.route("/add_texts", methods=["POST"])
    def add_texts():
        payload = request.get_json(silent=True) or {}
        texts = payload.get("texts")
        if not isinstance(texts, list) or not texts:
            return jsonify({"error": "texts 必须为非空字符串列表"}), 400

        vectors = encode_semantic_vectors(texts, dim=cluster.dimension)
        added = cluster.ingest_texts(texts, vectors)
        return jsonify({"added": added, "shards": cluster.num_shards}), 200

    @app.route("/search", methods=["POST"])
    def search():
        payload = request.get_json(silent=True) or {}
        queries = payload.get("queries")
        top_k = int(payload.get("top_k", 5))
        if not isinstance(queries, list) or not queries:
            return jsonify({"error": "queries 必须为非空字符串列表"}), 400
        if top_k <= 0:
            return jsonify({"error": "top_k 必须为正整数"}), 400

        q_vecs = encode_semantic_vectors(queries, dim=cluster.dimension)
        results = cluster.scatter_gather_search(q_vecs, top_k=top_k)
        return jsonify({"results": results}), 200

    return app


def main() -> None:
    cluster = DistributedSemanticCluster(num_shards=4, dimension=128, metric="IP")
    sample_docs = [
        "语义向量检索通过高维空间相似度查找相关文档",
        "分布式向量数据库通过分片扩展海量索引容量",
        "HNSW 与 IVF 索引在召回率与检索延迟之间权衡",
        "家常番茄炒蛋与清蒸鲈鱼的做法步骤说明",
    ]
    doc_vecs = encode_semantic_vectors(sample_docs, dim=cluster.dimension)
    cluster.ingest_texts(sample_docs, doc_vecs)

    q_vecs = encode_semantic_vectors(["分布式语义向量检索"], dim=cluster.dimension)
    hits = cluster.scatter_gather_search(q_vecs, top_k=3)[0]
    print("分布式检索 Top-3 结果：")
    for rank, h in enumerate(hits, start=1):
        print(f"  #{rank} | doc_id={h['doc_id']} | shard={h['shard_id']} | score={h['score']:.4f} | text={h['text']}")

    # 如需启动 HTTP 服务，可取消下方注释：
    # app = create_app(cluster)
    # app.run(host="0.0.0.0", port=5000)


if __name__ == "__main__":
    main()
