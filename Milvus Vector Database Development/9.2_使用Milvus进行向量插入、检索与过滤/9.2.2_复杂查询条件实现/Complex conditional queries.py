import numpy as np
from pymilvus import (
    Collection,
    CollectionSchema,
    DataType,
    FieldSchema,
    connections,
    utility,
)

COLLECTION_NAME = "complex_query_example"

# 1. 连接 Milvus
connections.connect(
    alias="default",
    host="127.0.0.1",
    port="19530",
)

# 幂等清理旧集合
if utility.has_collection(COLLECTION_NAME):
    utility.drop_collection(COLLECTION_NAME)

# 2. 定义多字段 Schema（主键 + 分类 + 数值评分 + 向量）
fields = [
    FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=False),
    FieldSchema(name="category", dtype=DataType.VARCHAR, max_length=20),
    FieldSchema(name="score", dtype=DataType.FLOAT),
    FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=128),
]
schema = CollectionSchema(fields, description="Complex query schema with scalar filters")

collection = Collection(name=COLLECTION_NAME, schema=schema)
print(f"Collection '{COLLECTION_NAME}' created.")

# 3. 生成并插入数据（3 个类别，每类 1000 条，共 3000 条）
rng = np.random.default_rng(42)
categories = ["category_A", "category_B", "category_C"]
num_per_cat = 1000
dim = 128

all_ids = []
all_categories = []
all_scores = []
all_vectors = []

for cat_idx, category in enumerate(categories):
    start_id = len(all_ids)
    ids = list(range(start_id, start_id + num_per_cat))
    cats = [category] * num_per_cat
    # 让不同类别的 score 分布略有差异，便于验证组合过滤
    scores = (rng.random(num_per_cat, dtype=np.float32) * 100.0 + cat_idx * 10.0).astype("float32")
    vectors = rng.random((num_per_cat, dim), dtype=np.float32)

    all_ids.extend(ids)
    all_categories.extend(cats)
    all_scores.extend(scores.tolist())
    all_vectors.append(vectors)

all_vectors = np.vstack(all_vectors)
collection.insert([all_ids, all_categories, all_scores, all_vectors])
collection.flush()
print(f"Inserted {len(all_ids)} vectors; persisted count = {collection.num_entities}.")

# 4. 创建向量索引并等待完成
index_params = {
    "index_type": "IVF_FLAT",
    "metric_type": "L2",
    "params": {"nlist": 128},
}
collection.create_index(field_name="embedding", index_params=index_params)
utility.wait_for_index_building_complete(COLLECTION_NAME)
print("Index built successfully.")

# 5. 加载集合到内存（检索与查询前必须执行）
collection.load()
utility.wait_for_loading_complete(COLLECTION_NAME)
print("Collection loaded into memory.")

# 6. 复杂混合检索：多标量条件组合（in + 范围 + and/or）+ 向量相似性 + 返回标量字段
query_vector = rng.random((1, dim), dtype=np.float32)
complex_expr = '(category in ["category_A", "category_B"]) and (score >= 20.0 and score <= 80.0)'

search_results = collection.search(
    data=query_vector,
    anns_field="embedding",
    param={"metric_type": "L2", "params": {"nprobe": 10}},
    limit=5,
    expr=complex_expr,
    output_fields=["category", "score"],
    consistency_level="Session",
)

print(f"\n--- Complex Vector Search with expr: {complex_expr} ---")
for hit in search_results[0]:
    cat_val = hit.entity.get("category")
    score_val = hit.entity.get("score")
    print(f"ID: {hit.id}, Distance: {hit.distance:.4f}, category: {cat_val}, score: {score_val:.2f}")

# 7. 纯标量条件查询（不走向量检索，按标量表达式过滤与统计）
scalar_expr = 'category == "category_A" and score > 90.0'
scalar_hits = collection.query(
    expr=scalar_expr,
    output_fields=["id", "category", "score"],
    limit=5,
)
print(f"\n--- Scalar Query with expr: {scalar_expr} (showing up to 5) ---")
for row in scalar_hits:
    print(row)

# 8. 清理资源
collection.release()
utility.drop_collection(COLLECTION_NAME)
connections.disconnect("default")
print("\nCollection released, dropped, and disconnected.")
