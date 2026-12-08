import time
from typing import Dict, List, Optional, Tuple
import faiss
import numpy as np


def generate_vectors(
    num_vectors: int = 100000,
    dimension: int = 128,
    seed: int = 42,
) -> np.ndarray:
    """生成指定规模和维度的 float32 向量。"""
    rng = np.random.default_rng(seed)
    return rng.random((num_vectors, dimension), dtype="float32")


def create_cpu_index(
    dimension: int,
    use_ivf: bool = False,
    nlist: int = 256,
) -> faiss.Index:
    """创建 CPU 侧 FAISS 索引。"""
    if use_ivf:
        quantizer = faiss.IndexFlatL2(dimension)
        return faiss.IndexIVFFlat(quantizer, dimension, nlist, faiss.METRIC_L2)
    return faiss.IndexFlatL2(dimension)


def build_gpu_index_with_timing(
    vectors: np.ndarray,
    use_ivf: bool = False,
    nlist: int = 256,
    gpu_id: int = 0,
) -> Tuple[faiss.GpuIndex, faiss.StandardGpuResources, float]:
    """
    构建 GPU FAISS 索引并返回（GPU 索引、GPU 资源对象、总构建耗时秒）。
    需保留 gpu_resources 引用以维持显存池生命周期。
    """
    if not hasattr(faiss, "StandardGpuResources"):
        raise RuntimeError("当前安装的 faiss 未启用 GPU 支持（请安装 faiss-gpu）")

    dimension = vectors.shape[1]
    gpu_resources = faiss.StandardGpuResources()

    start = time.perf_counter()
    cpu_index = create_cpu_index(dimension=dimension, use_ivf=use_ivf, nlist=nlist)
    if use_ivf:
        cpu_index.train(vectors)
    gpu_index = faiss.index_cpu_to_gpu(gpu_resources, gpu_id, cpu_index)
    gpu_index.add(vectors)
    build_time = time.perf_counter() - start
    return gpu_index, gpu_resources, build_time


def build_cpu_index_with_timing(
    vectors: np.ndarray,
    use_ivf: bool = False,
    nlist: int = 256,
) -> Tuple[faiss.Index, float]:
    """构建 CPU FAISS 索引并返回（CPU 索引、总构建耗时秒）。"""
    dimension = vectors.shape[1]
    start = time.perf_counter()
    index = create_cpu_index(dimension=dimension, use_ivf=use_ivf, nlist=nlist)
    if use_ivf:
        index.train(vectors)
    index.add(vectors)
    build_time = time.perf_counter() - start
    return index, build_time


def benchmark_search(
    index: faiss.Index,
    queries: np.ndarray,
    top_k: int = 10,
    nprobe: Optional[int] = None,
) -> Tuple[float, float, np.ndarray, np.ndarray]:
    """
    执行批量向量检索，返回（总耗时秒、QPS、距离矩阵、索引矩阵）。
    """
    if nprobe is not None and hasattr(index, "nprobe"):
        index.nprobe = nprobe

    # 预热一次，避免首次内核初始化影响计时
    warmup_n = min(10, len(queries))
    _ = index.search(queries[:warmup_n], top_k)

    start = time.perf_counter()
    distances, indices = index.search(queries, top_k)
    elapsed = time.perf_counter() - start
    qps = len(queries) / max(elapsed, 1e-9)
    return elapsed, qps, distances, indices


def compute_recall_at_k(gt_indices: np.ndarray, pred_indices: np.ndarray, k: int) -> float:
    """计算近似检索结果相对于精确真值的平均 Recall@K。"""
    recalls: List[float] = []
    for gt_row, pred_row in zip(gt_indices[:, :k], pred_indices[:, :k]):
        gt_set = set(gt_row.tolist())
        pred_set = set(pred_row.tolist())
        recalls.append(len(gt_set & pred_set) / float(k))
    return float(np.mean(recalls))


def test_gpu_acceleration() -> None:
    num_vectors = 100000
    num_queries = 500
    dimension = 128
    top_k = 10
    nlist = 256
    nprobe = 16

    database_vectors = generate_vectors(num_vectors=num_vectors, dimension=dimension, seed=42)
    query_vectors = generate_vectors(num_vectors=num_queries, dimension=dimension, seed=100)

    # 1. CPU 与 GPU Flat 对比（精确检索真值基准）
    cpu_flat, cpu_flat_build = build_cpu_index_with_timing(database_vectors, use_ivf=False)
    cpu_flat_time, cpu_flat_qps, _, gt_indices = benchmark_search(cpu_flat, query_vectors, top_k=top_k)

    results: List[Dict[str, object]] = [
        {
            "name": "CPU Flat",
            "build_s": cpu_flat_build,
            "search_s": cpu_flat_time,
            "qps": cpu_flat_qps,
            "recall@10": 1.0,
        }
    ]

    if hasattr(faiss, "StandardGpuResources"):
        gpu_flat, _res_flat, gpu_flat_build = build_gpu_index_with_timing(
            database_vectors, use_ivf=False, gpu_id=0
        )
        gpu_flat_time, gpu_flat_qps, _, gpu_flat_idx = benchmark_search(
            gpu_flat, query_vectors, top_k=top_k
        )
        results.append(
            {
                "name": "GPU Flat",
                "build_s": gpu_flat_build,
                "search_s": gpu_flat_time,
                "qps": gpu_flat_qps,
                "recall@10": compute_recall_at_k(gt_indices, gpu_flat_idx, k=top_k),
            }
        )

        # 2. GPU IVF 对比（带 nprobe 参数）
        gpu_ivf, _res_ivf, gpu_ivf_build = build_gpu_index_with_timing(
            database_vectors, use_ivf=True, nlist=nlist, gpu_id=0
        )
        gpu_ivf_time, gpu_ivf_qps, _, gpu_ivf_idx = benchmark_search(
            gpu_ivf, query_vectors, top_k=top_k, nprobe=nprobe
        )
        results.append(
            {
                "name": f"GPU IVF (nprobe={nprobe})",
                "build_s": gpu_ivf_build,
                "search_s": gpu_ivf_time,
                "qps": gpu_ivf_qps,
                "recall@10": compute_recall_at_k(gt_indices, gpu_ivf_idx, k=top_k),
            }
        )
    else:
        print("提示：当前环境为 CPU 版 faiss，跳过 GPU 索引对比。")

    print(f"\n{'Mode':<22} | {'Build(s)':>8} | {'Search(s)':>9} | {'QPS':>10} | {'Recall@10':>9}")
    print("-" * 68)
    for row in results:
        print(
            f"{str(row['name']):<22} | {row['build_s']:>8.4f} | {row['search_s']:>9.4f} | "
            f"{row['qps']:>10.1f} | {row['recall@10']:>9.4f}"
        )


if __name__ == "__main__":
    test_gpu_acceleration()
