import time
import threading
import numpy as np
from pymilvus import (
    Collection,
    CollectionSchema,
    DataType,
    FieldSchema,
    connections,
    utility,
)

COLLECTION_NAME = "parallel_optimization"

# 1. 连接 Milvus
connections.connect(alias="default", host="127.0.0.1", port="19530")

if utility.has_collection(COLLECTION_NAME):
    utility.drop_collection(COLLECTION_NAME)

# 2. 定义 Schema 并创建集合（配置 shards_num 提升并发读写路由能力）
fields = [
    FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
    FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=128),
]
schema = CollectionSchema(fields, description="Parallel optimization and index maintenance")
collection = Collection(name=COLLECTION_NAME, schema=schema, shards_num=2)
print(f"Collection '{COLLECTION_NAME}' created with shards_num=2.")

# 3. 写入初始数据并刷盘
rng = np.random.default_rng(42)
num_vectors = 10000
dim = 128

vectors = rng.random((num_vectors, dim), dtype=np.float32)
collection.insert([vectors])
collection.flush()
print(f"Inserted {num_vectors} initial vectors; num_entities={collection.num_entities}.")

# 4. 创建向量索引并等待构建完成
index_params = {
    "index_type": "IVF_FLAT",
    "metric_type": "L2",
    "params": {"nlist": 128},
}
collection.create_index(field_name="embedding", index_params=index_params)
utility.wait_for_index_building_complete(COLLECTION_NAME)
print("Initial index built.")

# 5. 加载集合到查询内存（检索前必须执行）
collection.load()
utility.wait_for_loading_complete(COLLECTION_NAME)
print("Collection loaded into memory.")

# 6. 线程安全的并发检索函数（统计每线程耗时与命中结果）
print_lock = threading.Lock()
results_lock = threading.Lock()


def run_concurrent_search(query_batch: np.ndarray, num_threads: int = 5, rounds: int = 3) -> dict:
    latencies_ms = []
    sample_hits = None

    def worker(thread_id: int) -> None:
        nonlocal sample_hits
        local_latencies = []
        last_res = None
        for _ in range(rounds):
            t0 = time.perf_counter()
            res = collection.search(
                data=query_batch,
                anns_field="embedding",
                param={"metric_type": "L2", "params": {"nprobe": 10}},
                limit=5,
                consistency_level="Session",
            )
            local_latencies.append((time.perf_counter() - t0) * 1000.0)
            last_res = res

        with results_lock:
            latencies_ms.extend(local_latencies)
            if sample_hits is None and last_res is not None:
                sample_hits = [hit.id for hit in last_res[0]]

        with print_lock:
            avg_t = sum(local_latencies) / len(local_latencies)
            top_ids = [hit.id for hit in last_res[0]]
            print(f"  [Thread {thread_id}] avg={avg_t:.2f} ms, top5_ids={top_ids}")

    start_wall = time.perf_counter()
    threads = [
        threading.Thread(target=worker, args=(tid,))
        for tid in range(num_threads)
    ]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    wall_sec = max(time.perf_counter() - start_wall, 1e-9)

    total_queries = num_threads * rounds
    qps = total_queries / wall_sec
    avg_lat = sum(latencies_ms) / max(len(latencies_ms), 1)
    return {
        "total_queries": total_queries,
        "wall_sec": wall_sec,
        "qps": qps,
        "avg_latency_ms": avg_lat,
        "sample_ids": sample_hits or [],
    }


query_vectors = rng.random((5, dim), dtype=np.float32)

print("\n--- Phase 1: Concurrent Search Before Update ---")
stats_before = run_concurrent_search(query_vectors, num_threads=5, rounds=3)
print(
    f"Before update -> QPS: {stats_before['qps']:.2f}, "
    f"avg_latency: {stats_before['avg_latency_ms']:.2f} ms"
)

# 7. 新增数据并触发刷盘与索引构建
new_vectors = rng.random((5000, dim), dtype=np.float32)
collection.insert([new_vectors])
collection.flush()
utility.wait_for_index_building_complete(COLLECTION_NAME)
print(f"\nInserted 5000 new vectors; persisted num_entities={collection.num_entities}.")

# 8. 查询真实存在的 ID 并执行删除，随后触发 Compaction 清理与合并段
existing_rows = collection.query(
    expr="id >= 0",
    output_fields=["id"],
    limit=1000,
    consistency_level="Strong",
)
delete_ids = [row["id"] for row in existing_rows[:500]]

if delete_ids:
    expr = f"id in {delete_ids}"
    collection.delete(expr)
    collection.flush()
    print(f"Deleted {len(delete_ids)} existing IDs.")

    collection.compact()
    print("Compaction triggered.")
    for _ in range(30):
        try:
            state = collection.get_compaction_state()
            if getattr(state, "state", None) == 2:
                break
        except Exception:
            break
        time.sleep(0.5)

    utility.wait_for_index_building_complete(COLLECTION_NAME)
    print("Compaction and index maintenance completed.")

# 9. 再次并发检索，验证已删除 ID 不再出现并对比吞吐与延迟
print("\n--- Phase 2: Concurrent Search After Insert, Delete & Compaction ---")
stats_after = run_concurrent_search(query_vectors, num_threads=5, rounds=3)
deleted_set = set(delete_ids)
leaked_deleted_ids = [hid for hid in stats_after["sample_ids"] if hid in deleted_set]
print(
    f"After update -> QPS: {stats_after['qps']:.2f}, "
    f"avg_latency: {stats_after['avg_latency_ms']:.2f} ms, "
    f"leaked_deleted_ids: {leaked_deleted_ids}"
)

# 10. 清理资源
collection.release()
utility.drop_collection(COLLECTION_NAME)
connections.disconnect("default")
print("\nCollection released, dropped, and disconnected.")
