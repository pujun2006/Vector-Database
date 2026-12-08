import math
import re
from typing import Dict, List, Optional, Tuple
import numpy as np
from pymilvus import (
    AnnSearchRequest,
    Collection,
    CollectionSchema,
    DataType,
    FieldSchema,
    RRFRanker,
    connections,
    utility,
)


def connect_to_milvus(host: str = "localhost", port: str = "19530", alias: str = "default") -> None:
    """连接 Milvus 服务。"""
    connections.connect(alias=alias, host=host, port=port)
    print(f"Connected to Milvus at {host}:{port}")


def get_or_create_hybrid_collection(
    collection_name: str,
    dim: int = 128,
    recreate: bool = False,
) -> Collection:
    """
    创建支持稠密语义向量、稀疏关键词向量及标量元数据过滤的 Collection。
    """
    if utility.has_collection(collection_name):
        if recreate:
            utility.drop_collection(collection_name)
            print(f"Dropped existing collection '{collection_name}'")
        else:
            return Collection(name=collection_name)

    fields = [
        FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
        FieldSchema(name="doc_text", dtype=DataType.VARCHAR, max_length=512),
        FieldSchema(name="category", dtype=DataType.VARCHAR, max_length=32),
        FieldSchema(name="timestamp", dtype=DataType.INT64),
        FieldSchema(name="dense_embedding", dtype=DataType.FLOAT_VECTOR, dim=dim),
        FieldSchema(name="sparse_keywords", dtype=DataType.SPARSE_FLOAT_VECTOR),
    ]
    schema = CollectionSchema(
        fields=fields,
        description="Collection for semantic vector search, keyword matching, and metadata filtering",
    )
    collection = Collection(name=collection_name, schema=schema)
    print(f"Created hybrid collection '{collection_name}' (dim={dim})")
    return collection


def build_semantic_and_keyword_features(
    texts: List[str],
    dim: int = 128,
    seed: int = 42,
) -> Tuple[np.ndarray, List[Dict[int, float]]]:
    """
    构造演示用语义向量（L2 归一化）与关键词稀疏向量（词哈希 -> 权重）。
    实际生产中，dense_embedding 应由 BGE/E5 等 Embedding 模型生成，
    sparse_keywords 可由 SPLADE/BM25/分词词频映射生成。
    """
    rng = np.random.default_rng(seed)
    # 用主题词锚点生成具有语义聚类的模拟向量
    topic_anchors = {
        "向量": rng.normal(loc=1.0, scale=0.1, size=dim),
        "检索": rng.normal(loc=0.8, scale=0.1, size=dim),
        "语义": rng.normal(loc=0.9, scale=0.1, size=dim),
        "过滤": rng.normal(loc=-0.8, scale=0.1, size=dim),
        "索引": rng.normal(loc=0.6, scale=0.1, size=dim),
    }

    dense_vecs = np.zeros((len(texts), dim), dtype="float32")
    sparse_vecs: List[Dict[int, float]] = []

    for idx, text in enumerate(texts):
        tokens = [t.lower() for t in re.findall(r"[\w\u4e00-\u9fff]+", text)]
        vec = rng.normal(scale=0.05, size=dim)
        tf: Dict[int, float] = {}

        for tok in tokens:
            if tok in topic_anchors:
                vec = vec + topic_anchors[tok]
            # 将关键词映射到稀疏向量维度 ID（生产环境建议结合 IDF 权重）
            dim_id = abs(hash(tok)) % 100000
            tf[dim_id] = tf.get(dim_id, 0.0) + 1.0

        # 对词频做对数平滑
        sparse_vec = {k: round(1.0 + math.log(v), 4) for k, v in tf.items()}
        sparse_vecs.append(sparse_vec)

        norm = np.linalg.norm(vec)
        dense_vecs[idx] = (vec / norm).astype("float32") if norm > 1e-12 else vec.astype("float32")

    return dense_vecs, sparse_vecs


def insert_flush_and_index(
    collection: Collection,
    texts: List[str],
    categories: List[str],
    timestamps: List[int],
    dense_vecs: np.ndarray,
    sparse_vecs: List[Dict[int, float]],
) -> None:
    """插入数据、落盘并分别为稠密向量与稀疏关键词向量创建索引。"""
    entities = [
        texts,
        categories,
        timestamps,
        dense_vecs.tolist(),
        sparse_vecs,
    ]
    insert_res = collection.insert(entities)
    collection.flush()
    print(f"Inserted {insert_res.insert_count} records and flushed to storage")

    if not collection.has_index(index_name="dense_idx"):
        collection.create_index(
            field_name="dense_embedding",
            index_name="dense_idx",
            index_params={
                "index_type": "IVF_FLAT",
                "metric_type": "IP",
                "params": {"nlist": 64},
            },
        )

    if not collection.has_index(index_name="sparse_idx"):
        collection.create_index(
            field_name="sparse_keywords",
            index_name="sparse_idx",
            index_params={
                "index_type": "SPARSE_INVERTED_INDEX",
                "metric_type": "IP",
            },
        )
    print("Created dense and sparse vector indexes")


def build_filter_expr(
    categories: Optional[List[str]] = None,
    time_range: Optional[Tuple[int, int]] = None,
) -> Optional[str]:
    """安全拼接标量元数据过滤表达式。"""
    clauses: List[str] = []
    if categories:
        quoted = ", ".join(f'"{c}"' for c in categories)
        clauses.append(f"category in [{quoted}]")
    if time_range:
        start_ts, end_ts = time_range
        clauses.append(f"timestamp >= {int(start_ts)} and timestamp <= {int(end_ts)}")
    return " and ".join(clauses) if clauses else None


def hybrid_search_with_metadata(
    collection: Collection,
    query_dense: np.ndarray,
    query_sparse: Dict[int, float],
    top_k: int = 5,
    categories: Optional[List[str]] = None,
    time_range: Optional[Tuple[int, int]] = None,
) -> None:
    """执行结合标量元数据过滤的稠密语义向量 + 稀疏关键词混合检索。"""
    collection.load()
    expr = build_filter_expr(categories=categories, time_range=time_range)

    dense_req = AnnSearchRequest(
        data=[query_dense.tolist()],
        anns_field="dense_embedding",
        param={"metric_type": "IP", "params": {"nprobe": 16}},
        limit=top_k * 2,
        expr=expr,
    )
    sparse_req = AnnSearchRequest(
        data=[query_sparse],
        anns_field="sparse_keywords",
        param={"metric_type": "IP"},
        limit=top_k * 2,
        expr=expr,
    )

    results = collection.hybrid_search(
        reqs=[dense_req, sparse_req],
        rerank=RRFRanker(k=60),
        limit=top_k,
        output_fields=["doc_text", "category", "timestamp"],
    )

    print(f"\nHybrid Search Results (filter={expr or 'None'}):")
    for hits in results:
        for rank, hit in enumerate(hits, start=1):
            print(
                f"  #{rank} | id={hit.id} | score={hit.score:.4f} | "
                f"cat={hit.entity.get('category')} | ts={hit.entity.get('timestamp')} | "
                f"text={hit.entity.get('doc_text')}"
            )


def main() -> None:
    collection_name = "semantic_keyword_metadata_demo"
    dim = 128

    docs = [
        "语义检索结合向量索引提升文档召回准确率",
        "向量数据库通过过滤元数据缩小候选集",
        "关键词匹配与索引优化可提高检索响应速度",
        "今日金融市场波动与宏观经济数据解读",
        "分布式存储系统的日志落盘与恢复机制",
    ]
    categories = ["tech", "tech", "tech", "finance", "tech"]
    timestamps = [1700000100, 1700000200, 1700000300, 1700000400, 1700000500]

    dense_vecs, sparse_vecs = build_semantic_and_keyword_features(docs, dim=dim)

    connect_to_milvus(host="localhost", port="19530")
    collection = get_or_create_hybrid_collection(
        collection_name=collection_name,
        dim=dim,
        recreate=True,
    )
    insert_flush_and_index(
        collection=collection,
        texts=docs,
        categories=categories,
        timestamps=timestamps,
        dense_vecs=dense_vecs,
        sparse_vecs=sparse_vecs,
    )

    query_text = "语义向量检索与索引过滤"
    q_dense, q_sparse_list = build_semantic_and_keyword_features([query_text], dim=dim, seed=123)

    hybrid_search_with_metadata(
        collection=collection,
        query_dense=q_dense[0],
        query_sparse=q_sparse_list[0],
        top_k=3,
        categories=["tech"],
        time_range=(1700000000, 1700000600),
    )


if __name__ == "__main__":
    main()
