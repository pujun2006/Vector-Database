from typing import Dict, List, Optional, Tuple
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


def get_or_create_multidimensional_collection(
    collection_name: str,
    dim: int = 128,
    recreate: bool = False,
) -> Collection:
    """
    创建或复用支持多维度元数据过滤与语义向量检索的 Collection。
    """
    if utility.has_collection(collection_name):
        if recreate:
            utility.drop_collection(collection_name)
            print(f"Dropped existing collection '{collection_name}'")
        else:
            return Collection(name=collection_name)

    fields = [
        FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
        FieldSchema(name="item_name", dtype=DataType.VARCHAR, max_length=128),
        FieldSchema(name="category", dtype=DataType.VARCHAR, max_length=50),
        FieldSchema(name="price", dtype=DataType.FLOAT),
        FieldSchema(name="rating", dtype=DataType.FLOAT),
        FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=dim),
    ]
    schema = CollectionSchema(
        fields=fields,
        description="Multi-dimensional semantic search collection with scalar metadata",
    )
    collection = Collection(name=collection_name, schema=schema)
    print(f"Created collection '{collection_name}' (dim={dim})")
    return collection


def generate_semantic_items(
    num_items: int,
    dim: int = 128,
    seed: int = 42,
) -> Tuple[List[str], List[str], np.ndarray, np.ndarray, np.ndarray]:
    """
    生成带语义类别聚类的商品名称、多维属性及 L2 归一化语义向量。
    生产环境中，embedding 应由文本/多模态 Embedding 模型编码生成。
    """
    rng = np.random.default_rng(seed)
    categories = ["electronics", "fashion", "books"]
    category_templates = {
        "electronics": ["无线降噪耳机", "轻薄办公笔记本", "机械键盘外设", "智能手表设备"],
        "fashion": ["透气运动夹克", "纯棉通勤衬衫", "轻量跑鞋", "帆布双肩背包"],
        "books": ["向量检索实战指南", "分布式系统设计", "机器学习数学基础", "现代操作系统原理"],
    }

    # 为每个类别构造语义中心，模拟同类商品在向量空间中的聚集特征
    class_centers: Dict[str, np.ndarray] = {}
    for idx, cat in enumerate(categories):
        center = rng.normal(loc=idx * 0.8, scale=0.4, size=dim).astype("float32")
        class_centers[cat] = center / np.linalg.norm(center)

    item_names: List[str] = []
    assigned_categories: List[str] = []
    vectors = np.zeros((num_items, dim), dtype="float32")

    for i in range(num_items):
        cat = categories[i % len(categories)]
        templates = category_templates[cat]
        assigned_categories.append(cat)
        item_names.append(f"{templates[i % len(templates)]} #{i + 1}")

        noise = rng.normal(scale=0.12, size=dim).astype("float32")
        vec = class_centers[cat] + noise
        vectors[i] = vec / np.linalg.norm(vec)

    prices = np.round(rng.uniform(20.0, 999.0, size=num_items), 2).astype("float32")
    ratings = np.round(rng.uniform(2.5, 5.0, size=num_items), 2).astype("float32")
    return item_names, assigned_categories, prices, ratings, vectors


def insert_flush_and_index(
    collection: Collection,
    item_names: List[str],
    categories: List[str],
    prices: np.ndarray,
    ratings: np.ndarray,
    vectors: np.ndarray,
    index_type: str = "IVF_FLAT",
    metric_type: str = "IP",
    nlist: int = 64,
) -> None:
    """插入多维数据、执行 flush 落盘，并为向量字段创建索引。"""
    entities = [
        item_names,
        categories,
        prices.tolist(),
        ratings.tolist(),
        vectors.tolist(),
    ]
    insert_res = collection.insert(entities)
    collection.flush()
    print(f"Inserted {insert_res.insert_count} records and flushed segment(s)")

    if not collection.has_index(index_name="embedding_idx"):
        collection.create_index(
            field_name="embedding",
            index_name="embedding_idx",
            index_params={
                "index_type": index_type,
                "metric_type": metric_type,
                "params": {"nlist": nlist},
            },
        )
        print(f"Created index '{index_type}' with metric '{metric_type}'")


def build_filter_expr(
    category: Optional[str] = None,
    price_range: Optional[Tuple[float, float]] = None,
    min_rating: Optional[float] = None,
) -> Optional[str]:
    """构建合法的 Milvus 多维度标量过滤表达式。"""
    conditions: List[str] = []
    if category:
        safe_cat = category.replace('"', '\\"')
        conditions.append(f'category == "{safe_cat}"')
    if price_range:
        low, high = price_range
        conditions.append(f"price >= {float(low)} and price <= {float(high)}")
    if min_rating is not None:
        conditions.append(f"rating >= {float(min_rating)}")
    return " and ".join(conditions) if conditions else None


def search_with_multiple_filters(
    collection: Collection,
    query_vectors: np.ndarray,
    top_k: int = 5,
    metric_type: str = "IP",
    nprobe: int = 16,
    category: Optional[str] = None,
    price_range: Optional[Tuple[float, float]] = None,
    min_rating: Optional[float] = None,
):
    """加载集合到内存后，结合多维度元数据条件执行语义向量检索。"""
    collection.load()
    expr_query = build_filter_expr(
        category=category,
        price_range=price_range,
        min_rating=min_rating,
    )

    search_params = {"metric_type": metric_type, "params": {"nprobe": nprobe}}
    results = collection.search(
        data=query_vectors.tolist(),
        anns_field="embedding",
        param=search_params,
        limit=top_k,
        expr=expr_query,
        output_fields=["item_name", "category", "price", "rating"],
    )

    print(f"\nSearch results (filter={expr_query or 'None'}):")
    for q_idx, hits in enumerate(results):
        print(f"Query {q_idx + 1}:")
        for rank, hit in enumerate(hits, start=1):
            print(
                f"  #{rank} | id={hit.id} | score={hit.distance:.4f} | "
                f"name={hit.entity.get('item_name')} | "
                f"category={hit.entity.get('category')} | "
                f"price={hit.entity.get('price')} | "
                f"rating={hit.entity.get('rating')}"
            )
    return results


def main() -> None:
    collection_name = "multidimensional_semantic_search"
    dim = 128
    metric_type = "IP"  # 向量已做 L2 归一化时，内积（IP）等价于余弦相似度

    item_names, categories, prices, ratings, vectors = generate_semantic_items(
        num_items=1500,
        dim=dim,
        seed=42,
    )

    connect_to_milvus(host="localhost", port="19530")
    collection = get_or_create_multidimensional_collection(
        collection_name=collection_name,
        dim=dim,
        recreate=True,
    )
    insert_flush_and_index(
        collection=collection,
        item_names=item_names,
        categories=categories,
        prices=prices,
        ratings=ratings,
        vectors=vectors,
        index_type="IVF_FLAT",
        metric_type=metric_type,
        nlist=64,
    )

    # 构造带轻微语义扰动并重新归一化的查询向量，模拟真实用户查询
    rng = np.random.default_rng(100)
    perturbed = vectors[:2] + rng.normal(scale=0.1, size=(2, dim)).astype("float32")
    query_vectors = perturbed / np.linalg.norm(perturbed, axis=1, keepdims=True)

    search_with_multiple_filters(
        collection=collection,
        query_vectors=query_vectors,
        top_k=5,
        metric_type=metric_type,
        nprobe=16,
        category="electronics",
        price_range=(100.0, 600.0),
        min_rating=4.0,
    )


if __name__ == "__main__":
    main()
