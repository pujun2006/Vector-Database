import asyncio
import time
from typing import List, Tuple
import faiss
import numpy as np


def generate_vectors(num_vectors: int = 20000, dimension: int = 128, seed: int = 42) -> np.ndarray:
    """生成指定规模和维度的 float32 向量。"""
    rng = np.random.default_rng(seed)
    return rng.random((num_vectors, dimension), dtype="float32")


def build_faiss_index(vectors: np.ndarray) -> faiss.Index:
    """构建 FAISS 精确 L2 索引并入库。"""
    dimension = vectors.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(vectors)
    return index


def batch_query(index: faiss.Index, query_vectors: np.ndarray, top_k: int = 10) -> Tuple[np.ndarray, np.ndarray]:
    """整批执行向量检索，充分利用底层矩阵/SIMD 批处理能力。"""
    if query_vectors.size == 0:
        return np.empty((0, top_k), dtype="float32"), np.empty((0, top_k), dtype="int64")
    return index.search(query_vectors, top_k)


async def simulate_async_postprocess(batch_idx: int, delay: float = 0.02) -> str:
    """模拟非阻塞异步 I/O 阶段（如异步写日志、请求外部元数据服务等）。"""
    await asyncio.sleep(delay)
    return f"post_ok_{batch_idx}"


async def async_query_worker(
    index: faiss.Index,
    batch_idx: int,
    query_batch: np.ndarray,
    semaphore: asyncio.Semaphore,
    top_k: int = 10,
) -> Tuple[int, np.ndarray, np.ndarray, str]:
    """在并发限制下执行单个查询批次，并在完成后衔接异步 I/O 协程。"""
    loop = asyncio.get_running_loop()
    async with semaphore:
        distances, indices = await loop.run_in_executor(None, index.search, query_batch, top_k)
    io_status = await simulate_async_postprocess(batch_idx)
    return batch_idx, distances, indices, io_status


async def async_query_scheduler(
    index: faiss.Index,
    query_batches: List[np.ndarray],
    top_k: int = 10,
    max_concurrency: int = 4,
) -> List[Tuple[int, np.ndarray, np.ndarray, str]]:
    """并发调度多个查询批次，限制最大并发数避免资源争抢。"""
    semaphore = asyncio.Semaphore(max_concurrency)
    tasks = [
        async_query_worker(index, idx, batch, semaphore, top_k=top_k)
        for idx, batch in enumerate(query_batches)
    ]
    return await asyncio.gather(*tasks)


async def run_benchmark_and_demo() -> None:
    db_vectors = generate_vectors(num_vectors=20000, dimension=128, seed=42)
    query_vectors = generate_vectors(num_vectors=400, dimension=128, seed=99)
    top_k = 10

    index = build_faiss_index(db_vectors)
    print(f"索引构建完成，库向量数: {index.ntotal}")

    # 1. 整批查询计时
    start_batch = time.perf_counter()
    batch_distances, batch_indices = batch_query(index, query_vectors, top_k=top_k)
    batch_elapsed = time.perf_counter() - start_batch
    print(f"\n[整批查询] 耗时: {batch_elapsed * 1000:.2f} ms | 前2条距离: {np.round(batch_distances[:2, :3], 4)}")

    # 2. 分批并发调度 + 异步 I/O 衔接计时
    query_batches = np.array_split(query_vectors, 8)
    start_async = time.perf_counter()
    async_results = await async_query_scheduler(index, query_batches, top_k=top_k, max_concurrency=4)
    async_elapsed = time.perf_counter() - start_async

    print(f"[分批并发 + 异步I/O] 总耗时: {async_elapsed * 1000:.2f} ms | 完成批次数: {len(async_results)}")
    for batch_idx, dist, _, io_status in async_results[:3]:
        print(f"  批次 {batch_idx} | 状态: {io_status} | 首条 Top-3 距离: {np.round(dist[0, :3], 4)}")

    # 验证分批结果与整批结果是否一致
    merged_indices = np.vstack([item[2] for item in async_results])
    is_identical = np.array_equal(batch_indices, merged_indices)
    print(f"分批合并结果与整批结果完全一致: {is_identical}")


if __name__ == "__main__":
    asyncio.run(run_benchmark_and_demo())
