import numpy as np
from pymilvus import (
    Collection,
    CollectionSchema,
    DataType,
    FieldSchema,
    connections,
    utility,
)

COLLECTION_NAME = "bulk_insert_example"

# 1. 连接 Milvus（单机或集群的 Proxy 入口）
connections.connect(
    alias="default",
    host="127.0.0.1",
    port="19530",
)

# 幂等清理同名旧集合，避免旧 Schema 冲突
if utility.has_collection(COLLECTION_NAME):
    utility.drop_collection(COLLECTION_NAME)

# 2. 定义字段和集合模式
fields = [
    FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=False),
    FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=128),
]
schema = CollectionSchema(fields, description="Example schema for batch insertion")

# 3. 创建集合
collection = Collection(name=COLLECTION_NAME, schema=schema)
print(f"Collection '{collection.name}' created successfully.")


# 4. 数据预处理：向量 L2 归一化（防除零并保持 float32）
def preprocess_vectors(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(norms, 1e-12)


# 5. 生成模拟数据
rng = np.random.default_rng(42)
num_vectors = 10000
dim = 128

ids = list(range(num_vectors))
raw_vectors = rng.random((num_vectors, dim), dtype=np.float32)
processed_vectors = preprocess_vectors(raw_vectors)

# 6. 分批插入数据（每次 batch_size 条，共分多批写入）
batch_size = 1000
total_inserted = 0

for start in range(0, num_vectors, batch_size):
    end = min(start + batch_size, num_vectors)
    batch_ids = ids[start:end]
    batch_vectors = processed_vectors[start:end]

    res = collection.insert([batch_ids, batch_vectors])
    total_inserted += res.insert_count
    print(
        f"Batch {start // batch_size + 1}: inserted {res.insert_count} rows "
        f"(cumulative: {total_inserted}/{num_vectors})."
    )

# 7. 刷盘并检查持久化实体数
collection.flush()
print(f"Total entities in '{COLLECTION_NAME}': {collection.num_entities}")

# 8. 创建向量索引并等待构建完成
index_params = {
    "index_type": "IVF_FLAT",
    "metric_type": "L2",
    "params": {"nlist": 128},
}
collection.create_index(field_name="embedding", index_params=index_params)
utility.wait_for_index_building_complete(COLLECTION_NAME)
print("Index created and built successfully.")

# 9. 加载集合到查询内存（检索前必须执行）
collection.load()
utility.wait_for_loading_complete(COLLECTION_NAME)
print("Collection loaded into memory.")

# 10. 检索验证（注意检索向量也需做相同的预处理）
query_vector = preprocess_vectors(rng.random((1, dim), dtype=np.float32))
search_results = collection.search(
    data=query_vector,
    anns_field="embedding",
    param={"metric_type": "L2", "params": {"nprobe": 10}},
    limit=5,
)

for result in search_results[0]:
    print(f"ID: {result.id}, Distance: {result.distance:.4f}")

# 11. 释放并删除集合以清理资源
collection.release()
utility.drop_collection(COLLECTION_NAME)
connections.disconnect("default")
print("Collection dropped and disconnected.")
