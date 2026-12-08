import numpy as np
from pymilvus import (
    Collection,
    CollectionSchema,
    DataType,
    FieldSchema,
    Partition,
    connections,
    utility,
)

COLLECTION_NAME = "partition_example"

# 1. 连接 Milvus（单机或分布式集群的 Proxy 入口）
connections.connect(
    alias="default",
    host="127.0.0.1",
    port="19530",
)

# 若已存在同名集合，先清理以便重复运行
if utility.has_collection(COLLECTION_NAME):
    utility.drop_collection(COLLECTION_NAME)

# 2. 定义 Schema 并创建集合
fields = [
    FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=False),
    FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=128),
]
schema = CollectionSchema(fields, description="Partition and HA example schema")

collection = Collection(
    name=COLLECTION_NAME,
    schema=schema,
    shards_num=2,
)
print("Collection created successfully.")

# 3. 创建逻辑分区
partition1 = Partition(collection, "partition_1")
partition2 = Partition(collection, "partition_2")
print("Partitions created:", [p.name for p in collection.partitions])

# 4. 向不同分区插入数据（通过 id 段位区分分区归属，便于验证检索裁剪）
rng = np.random.default_rng(42)

ids1 = list(range(0, 1000))
vectors1 = rng.random((1000, 128), dtype=np.float32)

ids2 = list(range(1000, 2000))
vectors2 = rng.random((1000, 128), dtype=np.float32)

partition1.insert([ids1, vectors1])
partition2.insert([ids2, vectors2])
print(f"Inserted {len(ids1)} rows into partition_1 (id: 0..999).")
print(f"Inserted {len(ids2)} rows into partition_2 (id: 1000..1999).")

# 5. 创建索引并等待构建完成
index_params = {
    "index_type": "IVF_FLAT",
    "metric_type": "L2",
    "params": {"nlist": 128},
}
collection.create_index(field_name="vector", index_params=index_params)
utility.wait_for_index_building_complete(COLLECTION_NAME)
print("Index built successfully.")

# 6. 加载集合到查询节点内存
# 高可用相关参数说明：
# - 在多 QueryNode 集群中，可通过 replica_number=2 设置读副本（单机版通常只支持 1 副本，设过高会报错）
# - 也可按需仅加载指定分区：collection.load(partition_names=["partition_1"])
collection.load(replica_number=1)
utility.wait_for_loading_complete(COLLECTION_NAME)
print("Collection loaded into memory.")

# 7. 指定分区检索，验证分区裁剪效果（结果 id 应仅来自 partition_1）
query_vector = rng.random((1, 128), dtype=np.float32)
search_params = {"metric_type": "L2", "params": {"nprobe": 10}}

results = collection.search(
    data=query_vector,
    anns_field="vector",
    param=search_params,
    limit=10,
    partition_names=["partition_1"],
    consistency_level="Session",  # 可选: "Strong", "Session", "Bounded", "Eventually"
)

for query_idx, hits in enumerate(results):
    print(f"--- Query #{query_idx} hits in partition_1 ---")
    for hit in hits:
        print(f"ID: {hit.id}, Distance: {hit.distance:.4f}")

# 8. 查看查询段与副本分布信息（反映节点加载与分片状态）
print("Query segment info:", utility.get_query_segment_info(COLLECTION_NAME))

# 9. 清理资源
collection.release()
collection.drop()
connections.disconnect("default")
print("Collection released, dropped, and disconnected.")
