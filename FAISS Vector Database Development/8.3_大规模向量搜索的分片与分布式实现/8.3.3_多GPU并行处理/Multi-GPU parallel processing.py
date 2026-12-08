import time
import numpy as np
import faiss
import torch


def recall_at_k(ground_truth: np.ndarray, predicted: np.ndarray) -> float:
    """计算相对于精确真值的平均 Recall@K。"""
    scores = []
    for gt_row, pred_row in zip(ground_truth, predicted):
        gt_set = set(gt_row[gt_row != -1].tolist())
        if not gt_set:
            continue
        pred_set = set(pred_row[pred_row != -1].tolist())
        scores.append(len(gt_set & pred_set) / len(gt_set))
    return float(np.mean(scores)) if scores else 0.0


def build_multi_gpu_index(
    cpu_index: faiss.Index,
    shard: bool = True,
    use_float16: bool = False,
) -> tuple[faiss.Index, list[faiss.StandardGpuResources]]:
    """
    将 CPU 索引克隆到所有可用 GPU。
    - shard=True: 跨 GPU 切分向量数据（扩大总容量、单次大批量查询并行度高）
    - shard=False: 每张 GPU 持有完整索引副本（高并发/多查询吞吐扩展更直观）
    """
    num_gpus = faiss.get_num_gpus()
    if num_gpus < 2:
        raise RuntimeError(f"当前检测到可用 GPU 数量为 {num_gpus}，需要至少 2 张 GPU。")

    resources = [faiss.StandardGpuResources() for _ in range(num_gpus)]
    cloner_options = faiss.GpuMultipleClonerOptions()
    cloner_options.shard = shard
    cloner_options.useFloat16 = use_float16

    gpu_index = faiss.index_cpu_to_gpu_multiple(resources, cpu_index, cloner_options)
    return gpu_index, resources


def benchmark_search(
    index: faiss.Index,
    queries: np.ndarray,
    k: int,
    repeats: int = 10,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """预热后测量纯检索耗时（秒）与查询吞吐量（QPS）。"""
    q = np.ascontiguousarray(queries, dtype=np.float32)
    index.search(q, k)  # 预热

    if hasattr(faiss, "GpuIndex") and isinstance(index, faiss.GpuIndex):
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    dists = np.empty((q.shape[0], k), dtype=np.float32)
    inds = np.empty((q.shape[0], k), dtype=np.int64)
    for _ in range(repeats):
        dists, inds = index.search(q, k)

    if hasattr(faiss, "GpuIndex") and isinstance(index, faiss.GpuIndex):
        torch.cuda.synchronize()

    avg_elapsed_sec = (time.perf_counter() - t0) / repeats
    qps = q.shape[0] / avg_elapsed_sec if avg_elapsed_sec > 0 else 0.0
    return dists, inds, avg_elapsed_sec, qps


def main() -> None:
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        raise RuntimeError("需要至少两张可用 CUDA GPU 来运行本示例，请检查硬件环境。")

    rng = np.random.default_rng(42)
    dimension = 128
    num_vectors = 100000
    k = 5

    data = np.ascontiguousarray(rng.random((num_vectors, dimension), dtype=np.float32))
    test_data = np.ascontiguousarray(rng.random((10, dimension), dtype=np.float32))
    batch_query = np.ascontiguousarray(rng.random((1000, dimension), dtype=np.float32))

    # 1. 构建基础索引并添加向量数据
    base_index = faiss.IndexFlatL2(dimension)
    id_index = faiss.IndexIDMap(base_index)
    global_ids = np.arange(num_vectors, dtype=np.int64)
    id_index.add_with_ids(data, global_ids)

    # 2. 多 GPU 分片模式（shard=True）
    print("=== 1. 多 GPU 分片检索（shard=True）===")
    sharded_gpu_index, sharded_res = build_multi_gpu_index(id_index, shard=True, use_float16=False)
    sample_dists, sample_inds, _, _ = benchmark_search(sharded_gpu_index, test_data, k=k, repeats=5)

    print("前 3 条测试向量的 Top-5 检索结果 (全局ID, L2距离平方):")
    for i in range(min(3, test_data.shape[0])):
        print(f"  测试向量 {i + 1}:")
        for rank, (dist, idx) in enumerate(zip(sample_dists[i], sample_inds[i]), start=1):
            print(f"    排名 {rank}: 索引 {idx}, 距离 {dist:.6f}")

    _, batch_inds_sharded, batch_sec_sharded, qps_sharded = benchmark_search(
        sharded_gpu_index, batch_query, k=k, repeats=10
    )
    print(f"[shard=True] 1000 条批量查询平均耗时: {batch_sec_sharded * 1000:.2f} ms | 吞吐: {qps_sharded:.1f} QPS")

    # 3. 多 GPU 副本模式（shard=False）
    print("\n=== 2. 多 GPU 副本检索（shard=False）===")
    replica_gpu_index, replica_res = build_multi_gpu_index(id_index, shard=False, use_float16=False)
    _, batch_inds_replica, batch_sec_replica, qps_replica = benchmark_search(
        replica_gpu_index, batch_query, k=k, repeats=10
    )
    rec_vs_sharded = recall_at_k(batch_inds_sharded, batch_inds_replica)
    print(f"[shard=False] 1000 条批量查询平均耗时: {batch_sec_replica * 1000:.2f} ms | 吞吐: {qps_replica:.1f} QPS")
    print(f"副本模式相对分片模式 Recall@{k}: {rec_vs_sharded:.2%}")

    # 4. 释放 GPU 索引与资源
    sharded_gpu_index.reset()
    replica_gpu_index.reset()
    del sharded_gpu_index, replica_gpu_index, sharded_res, replica_res
    torch.cuda.empty_cache()
    print("\n已释放多 GPU 索引与显存资源。")


if __name__ == "__main__":
    main()
