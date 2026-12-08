import time
import numpy as np
from pymilvus import (
    Collection,
    CollectionSchema,
    DataType,
    FieldSchema,
    connections,
    utility,
)

COLLECTION_NAME = "example_collection"

# 1. 连接 Milvus 入口（单机或集群的 Proxy 地址均可）
connections.connect(
    alias="default",
    host="127.0.0.1",
    port="19530",
)

# 若已存在同名集合，先清理以便重复运行
if utility.has_collection(COLLECTION_NAME):
    utility.drop_collection(COLLECTION_NAME)

# 2. 定义 Schema 并创建集合（shards_num 控制分片数）
fields = [
    FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=False),
    FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=128),
]
schema = CollectionSchema(fields, description="Example collection schema")

collection = Collection(
    name=COLLECTION_NAME,
    schema=schema,
    shards_num=2,
)
print("Collection created successfully.")

# 3. 插入数据
rng = np.random.default_rng(42)
ids = list(range(1000))
vectors = rng.random((1000, 128), dtype=np.float32)

insert_res = collection.insert([ids, vectors])
print(f"Inserted {insert_res.insert_count} rows.")

# 4. 创建向量索引并等待构建完成
index_params = {
    "index_type": "IVF_FLAT",
    "metric_type": "L2",
    "params": {"nlist": 128},
}
collection.create_index(field_name="vector", index_params=index_params)
utility.wait_for_index_building_complete(COLLECTION_NAME)
print("Index built successfully.")

# 5. 加载集合到内存（检索与计数查询前必须执行）
collection.load()
utility.wait_for_loading_complete(COLLECTION_NAME)
print("Collection loaded into memory.")

# 6. 检索数据（两层遍历：外层为每条 query 的结果集，内层为具体命中项）
query_vector = rng.random((1, 128), dtype=np.float32)
search_params = {"metric_type": "L2", "params": {"nprobe": 10}}

results = collection.search(
    data=query_vector,
    anns_field="vector",
    param=search_params,
    limit=5,
    consistency_level="Session",
)

for query_idx, hits in enumerate(results):
    print(f"--- Query #{query_idx} top hits ---")
    for hit in hits:
        print(f"ID: {hit.id}, Distance: {hit.distance:.4f}")

# 7. 查看集合统计、索引信息与查询分段信息
collection.flush()
time.sleep(0.5)
count_res = collection.query(
    expr="id >= 0",
    output_fields=["count(*)"],
    consistency_level="Strong",
)
print("Persisted num_entities:", collection.num_entities)
print("Live query count(*):", count_res)
print("Index info:", [idx.to_dict() for idx in collection.indexes])
print("Query segment info:", utility.get_query_segment_info(COLLECTION_NAME))

# 8. 清理资源
collection.release()
collection.drop()
connections.disconnect("default")
print("Collection dropped and disconnected.")
