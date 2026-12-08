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

# 1. 连接 Milvus
connections.connect(alias="default", host="127.0.0.1", port="19530")

rng = np.random.default_rng(42)
num_vectors = 10000
dim = 128
top_k = 5

# 固定同一批数据与同一条查询向量，保证各索引对比公平
vectors = rng.random((num_vectors, dim), dtype=np.float32)
query_vector = rng.random((1, dim), dtype=np.float32)

# 2. 定义待对比的索引配置与对应检索参数
index_configs = [
    {
        "name": "FLAT",
        "index_params": {"index_type": "FLAT", "metric_type": "L2", "params": {}},
        "search_params": {"metric_type": "L2", "params": {}},
    },
    {
        "name": "IVF_FLAT",
        "index_params": {
            "index_type": "IVF_FLAT",
            "metric_type": "L2",
            "params": {"nlist": 128},
        },
        "search_params": {"metric_type": "L2", "params": {"nprobe": 10}},
    },
    {
        "name": "HNSW",
        "index_params": {
            "index_type": "HNSW",
            "metric_type": "L2",
            "params": {"M": 16, "efConstruction": 200},
        },
        "search_params": {"metric_type": "L2", "params": {"ef": 32}},
    },
    {
        "name": "IVF_PQ",
        "index_params": {
            "index_type": "IVF_PQ",
            "metric_type": "L2",
            "params": {"nlist": 128, "m": 16, "nbits": 8},
        },
        "search_params": {"metric_type": "L2", "params": {"nprobe": 16}},
    },
]


def create_and_load_collection(col_name: str, index_params: dict) -> tuple[Collection, float]:
    if utility.has_collection(col_name):
        utility.drop_collection(col_name)

    fields = [
        FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
        FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=dim),
    ]
    schema = CollectionSchema(fields, description=f"Benchmark for {col_name}")
    col = Collection(name=col_name, schema=schema)

    # auto_id=True 时只传入非主键字段列表
    col.insert([vectors])
    col.flush()

    t0 = time.perf_counter()
    col.create_index(field_name="embedding", index_params=index_params)
    utility.wait_for_index_building_complete(col_name)
    build_elapsed = time.perf_counter() - t0

    col.load()
    utility.wait_for_loading_complete(col_name)
    return col, build_elapsed


exact_ids = set()
summary = []

try:
    for cfg in index_configs:
        idx_name = cfg["name"]
        col_name = f"idx_cmp_{idx_name.lower()}"

        col, build_sec = create_and_load_collection(col_name, cfg["index_params"])

        # 预热一次，再测多次检索平均耗时
        _ = col.search(
            data=query_vector,
            anns_field="embedding",
            param=cfg["search_params"],
            limit=top_k,
        )

        runs = 10
        t0 = time.perf_counter()
        last_hits = None
        for _ in range(runs):
            res = col.search(
                data=query_vector,
                anns_field="embedding",
                param=cfg["search_params"],
                limit=top_k,
            )
            last_hits = res[0]
        avg_latency_ms = ((time.perf_counter() - t0) / runs) * 1000.0

        hit_ids = [hit.id for hit in last_hits]
        if idx_name == "FLAT":
            exact_ids = set(hit_ids)
            overlap = 1.0
        else:
            overlap = len(set(hit_ids) & exact_ids) / max(len(exact_ids), 1)

        summary.append(
            {
                "index": idx_name,
                "build_s": build_sec,
                "latency_ms": avg_latency_ms,
                "overlap_at_k": overlap,
                "top1_dist": last_hits[0].distance if len(last_hits) > 0 else None,
                "hit_ids": hit_ids,
            }
        )

        print(f"\n=== {idx_name} ===")
        for hit in last_hits:
            print(f"ID: {hit.id}, Distance: {hit.distance:.4f}")

        col.release()
        utility.drop_collection(col_name)

    print("\n=== Index Comparison Summary ===")
    print(f"{'Index':<10} {'Build(s)':<10} {'AvgSearch(ms)':<15} {'TopK Overlap':<14} {'Top1 Dist':<10}")
    for row in summary:
        print(
            f"{row['index']:<10} "
            f"{row['build_s']:<10.3f} "
            f"{row['latency_ms']:<15.3f} "
            f"{row['overlap_at_k']:<14.2f} "
            f"{row['top1_dist']:<10.4f}"
        )
finally:
    for cfg in index_configs:
        col_name = f"idx_cmp_{cfg['name'].lower()}"
        if utility.has_collection(col_name):
            utility.drop_collection(col_name)
    connections.disconnect("default")
    print("\nCleanup completed.")
