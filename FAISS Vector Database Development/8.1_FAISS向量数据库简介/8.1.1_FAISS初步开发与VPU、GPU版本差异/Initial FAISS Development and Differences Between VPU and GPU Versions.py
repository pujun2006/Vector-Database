import time
from typing import Optional, Tuple
import faiss
import numpy as np


def generate_dataset(
    num_vectors: int = 10000,
    dimension: int = 128,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """生成可复现的 float32 随机向量库与单条查询向量。"""
    rng = np.random.default_rng(seed)
    data = rng.random((num_vectors, dimension), dtype=np.float32)
    query_vector = rng.random((1, dimension), dtype=np.float32)
    return data, query_vector


def run_faiss_basic_demo(data: np.ndarray, query_vector: np.ndarray, k: int = 5) -> None:
    """FAISS 初步开发标准流程：建索引 -> 校验训练状态 -> 入库 -> Top-K 检索。"""
    dimension = data.shape[1]
    print("=== 1. FAISS 初步开发流程（CPU IndexFlatL2）===")
    print(f"向量库形状: {data.shape}, 查询向量形状: {query_vector.shape}, dtype: {data.dtype}")

    index = faiss.IndexFlatL2(dimension)
    print(f"索引是否已训练: {index.is_trained}")

    index.add(data)
    print(f"索引中向量总数 (ntotal): {index.ntotal}")

    distances, indices = index.search(query_vector, k)
    print(f"Top-{k} 索引 ID: {indices}")
    print(f"Top-{k} L2 距离平方: {distances}\n")


def benchmark_cpu(
    data: np.ndarray,
    query_vector: np.ndarray,
    k: int = 5,
    repeats: int = 20,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """CPU 版本索引构建与多次查询平均耗时统计。"""
    dimension = data.shape[1]
    cpu_index = faiss.IndexFlatL2(dimension)
    cpu_index.add(data)

    # 预热一次，减少首次调用冷启动抖动
    cpu_index.search(query_vector, k)

    start_t = time.perf_counter()
    distances = np.empty((1, k), dtype=np.float32)
    indices = np.empty((1, k), dtype=np.int64)
    for _ in range(repeats):
        distances, indices = cpu_index.search(query_vector, k)
    avg_elapsed = (time.perf_counter() - start_t) / repeats
    return distances, indices, avg_elapsed


def benchmark_gpu(
    data: np.ndarray,
    query_vector: np.ndarray,
    k: int = 5,
    device_id: int = 0,
    repeats: int = 20,
) -> Optional[Tuple[np.ndarray, np.ndarray, float]]:
    """GPU 版本索引迁移与查询测试；若当前环境无可用 GPU 则返回 None。"""
    if not hasattr(faiss, "StandardGpuResources"):
        return None

    try:
        res = faiss.StandardGpuResources()
        cpu_index = faiss.IndexFlatL2(data.shape[1])
        cpu_index.add(data)
        gpu_index = faiss.index_cpu_to_gpu(res, device_id, cpu_index)

        # 预热一次
        gpu_index.search(query_vector, k)

        start_t = time.perf_counter()
        distances = np.empty((1, k), dtype=np.float32)
        indices = np.empty((1, k), dtype=np.int64)
        for _ in range(repeats):
            distances, indices = gpu_index.search(query_vector, k)
        avg_elapsed = (time.perf_counter() - start_t) / repeats
        return distances, indices, avg_elapsed
    except Exception as exc:
        print(f"[提示] GPU 初始化或执行失败（{exc}），跳过 GPU 测试。")
        return None


def compare_backends(data: np.ndarray, query_vector: np.ndarray, k: int = 5, repeats: int = 20) -> None:
    """对比 CPU 与 GPU 检索结果一致性及平均延迟。"""
    print("=== 2. CPU vs. GPU 检索对比 ===")
    cpu_dist, cpu_idx, cpu_avg_sec = benchmark_cpu(data, query_vector, k=k, repeats=repeats)
    print(f"CPU Top-{k} 索引: {cpu_idx} | 单次平均耗时: {cpu_avg_sec * 1000:.3f} ms")

    gpu_result = benchmark_gpu(data, query_vector, k=k, device_id=0, repeats=repeats)
    if gpu_result is None:
        print("当前环境未启用 faiss-gpu 或无可用 CUDA 设备，仅完成 CPU 基准。")
        return

    gpu_dist, gpu_idx, gpu_avg_sec = gpu_result
    print(f"GPU Top-{k} 索引: {gpu_idx} | 单次平均耗时: {gpu_avg_sec * 1000:.3f} ms")
    print(f"索引结果完全一致: {np.array_equal(cpu_idx, gpu_idx)}")
    print(f"距离数值近似一致: {np.allclose(cpu_dist, gpu_dist, atol=1e-4)}\n")


if __name__ == "__main__":
    vectors, query = generate_dataset(num_vectors=10000, dimension=128, seed=42)
    run_faiss_basic_demo(vectors, query, k=5)
    compare_backends(vectors, query, k=5, repeats=20)
