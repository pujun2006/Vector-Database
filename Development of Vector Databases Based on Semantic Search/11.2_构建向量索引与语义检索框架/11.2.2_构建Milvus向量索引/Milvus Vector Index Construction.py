from typing import List, Optional
import numpy as np
from pymilvus import (
    Collection,
    CollectionSchema,
    DataType,
    FieldSchema,
    connections,
    utility,
)


def connect_to_milvus(host: str = "localhost", port: str = "19530", alias: str = "default") -> None:
    """连接 Milvus 服务。"""
    connections.connect(alias=alias, host=host, port=port)
    print(f"Connected to Milvus at {host}:{port}")


def get_or_create_collection(
    collection_name: str,
    dim: int = 128,
    recreate: bool = False,
    consistency_level: str = "Bounded",
) -> Collection:
    """
    获取或创建包含向量字段与业务标量字段的 Collection。
    若 recreate=True，会先删除同名旧集合。
    """
    if utility.has_collection(collection_name):
        if recreate:
            utility.drop_collection(collection_name)
            print(f"Dropped existing collection '{collection_name}'")
        else:
            collection = Collection(name=collection_name)
            print(f"Loaded existing collection '{collection_name}'")
            return collection

    fields = [
        FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
        FieldSchema(name="doc_id", dtype=DataType.VARCHAR, max_length=64),
        FieldSchema(name="category", dtype=DataType.VARCHAR, max_length=32),
        FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=dim),
    ]
    schema = CollectionSchema(
        fields=fields,
        description="Vector collection with metadata for semantic retrieval",
    )
    collection = Collection(
        name=collection_name,
        schema=schema,
        consistency_level=consistency_level,
    )
    print(f"Created collection '{collection_name}' (dim={dim})")
    return collection


def generate_normalized_vectors(num_vectors: int, dim: int, seed: int = 42) -> np.ndarray:
    """生成 L2 归一化的 float32 向量，更贴近余弦/内积向量检索场景。"""
    rng = np.random.default_rng(seed)
    vectors = rng.normal(size=(num_vectors, dim)).astype("float32")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.clip(norms, a_min=1e-12, a_max=None)


def insert_and_flush(
    collection: Collection,
    vectors: np.ndarray,
    categories: Optional[List[str]] = None,
) -> None:
    """插入向量与元数据并执行 flush 落盘，确保数据进入可索引状态。"""
    num_vectors = vectors.shape[0]
    if categories is None:
        pool = ["tech", "finance", "science", "life"]
        categories = [pool[i % len(pool)] for i in range(num_vectors)]

    doc_ids = [f"doc_{i:05d}" for i in range(num_vectors)]

    # pymilvus 按非自增字段顺序传入列数据
    entities = [
        doc_ids,
        categories,
        vectors.tolist(),
    ]
    mutation_result = collection.insert(entities)
    collection.flush()
    print(f"Inserted {mutation_result.insert_count} entities and flushed segment(s) to storage")


def build_vector_index(
    collection: Collection,
    field_name: str = "embedding",
    index_type: str = "IVF_FLAT",
    metric_type: str = "IP",
    nlist: int = 128,
) -> None:
    """为指定向量字段创建索引（若已存在则跳过）。"""
    if collection.has_index(index_name="vec_index"):
        print("Index 'vec_index' already exists, skipping creation")
        return

    index_params = {
        "index_type": index_type,
        "metric_type": metric_type,
        "params": {"nlist": nlist},
    }
    collection.create_index(
        field_name=field_name,
        index_params=index_params,
        index_name="vec_index",
    )
    print(f"Created index '{index_type}' with metric '{metric_type}' (nlist={nlist})")


def search_vectors(
    collection: Collection,
    query_vectors: np.ndarray,
    top_k: int = 5,
    metric_type: str = "IP",
    nprobe: int = 16,
    expr: Optional[str] = None,
) -> None:
    """先加载集合到内存，再执行向量检索并回传业务字段。"""
    collection.load()

    search_params = {
        "metric_type": metric_type,
        "params": {"nprobe": nprobe},
    }
    results = collection.search(
        data=query_vectors.tolist(),
        anns_field="embedding",
        param=search_params,
        limit=top_k,
        expr=expr,
        output_fields=["doc_id", "category"],
    )

    for q_idx, hits in enumerate(results):
        print(f"\nQuery {q_idx + 1} Top-{top_k} (filter={expr or 'None'}):")
        for rank, hit in enumerate(hits, start=1):
            doc_id = hit.entity.get("doc_id")
            category = hit.entity.get("category")
            print(
                f"  #{rank} | id={hit.id} | doc_id={doc_id} | "
                f"category={category} | score={hit.distance:.4f}"
            )


def main() -> None:
    collection_name = "semantic_docs_demo"
    dim = 128
    num_vectors = 2000
    metric_type = "IP"  # 向量已做 L2 归一化时，内积（IP）等价于余弦相似度

    connect_to_milvus(host="localhost", port="19530")
    collection = get_or_create_collection(
        collection_name=collection_name,
        dim=dim,
        recreate=True,
    )

    vectors = generate_normalized_vectors(num_vectors=num_vectors, dim=dim, seed=42)
    insert_and_flush(collection=collection, vectors=vectors)
    build_vector_index(
        collection=collection,
        field_name="embedding",
        index_type="IVF_FLAT",
        metric_type=metric_type,
        nlist=128,
    )

    # 构造独立查询向量（叠加轻微噪声模拟真实查询向量，而非直接用库内原向量）
    rng = np.random.default_rng(99)
    noise = rng.normal(scale=0.15, size=(2, dim)).astype("float32")
    raw_queries = vectors[:2] + noise
    query_vectors = raw_queries / np.linalg.norm(raw_queries, axis=1, keepdims=True)

    search_vectors(
        collection=collection,
        query_vectors=query_vectors,
        top_k=5,
        metric_type=metric_type,
        nprobe=16,
        expr='category == "tech"',
    )


if __name__ == "__main__":
    main()
