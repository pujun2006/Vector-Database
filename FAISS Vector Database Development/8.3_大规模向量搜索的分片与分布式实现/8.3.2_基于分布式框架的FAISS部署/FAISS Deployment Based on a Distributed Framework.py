import argparse
from concurrent import futures
import multiprocessing as mp
import time
import numpy as np
import faiss
import grpc

from grpc_services import faiss_pb2, faiss_pb2_grpc


class FaissShardServicer(faiss_pb2_grpc.FaissServiceServicer):
    """单个分片节点服务：维护带全局 ID 的 FAISS 索引并响应 Search 请求。"""

    def __init__(self, vectors: np.ndarray, global_ids: np.ndarray, dimension: int, metric: int = faiss.METRIC_L2):
        if vectors.ndim != 2 or vectors.shape[1] != dimension:
            raise ValueError(f"分片向量形状非法: 期望 (*, {dimension})，实际 {vectors.shape}")
        if len(vectors) != len(global_ids):
            raise ValueError("分片向量数量与全局 ID 数量不一致")

        self.dimension = dimension
        base_index = faiss.index_factory(dimension, "Flat", metric)
        self.index = faiss.IndexIDMap(base_index)

        if len(vectors) > 0:
            vecs_f32 = np.ascontiguousarray(vectors, dtype=np.float32)
            ids_i64 = np.ascontiguousarray(global_ids, dtype=np.int64)
            self.index.add_with_ids(vecs_f32, ids_i64)

    def Search(self, request: faiss_pb2.SearchRequest, context: grpc.ServicerContext) -> faiss_pb2.SearchResponse:
        if request.dimension != self.dimension:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, f"维度不匹配: 期望 {self.dimension}, 收到 {request.dimension}")
        if request.k <= 0 or request.num_queries <= 0:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, "k 和 num_queries 必须为正整数")

        query = np.frombuffer(request.query_bytes, dtype=np.float32).reshape(request.num_queries, request.dimension)
        query = np.ascontiguousarray(query, dtype=np.float32)

        effective_k = min(request.k, max(1, self.index.ntotal))
        if self.index.ntotal == 0:
            response = faiss_pb2.SearchResponse()
            for _ in range(request.num_queries):
                q_res = faiss_pb2.SingleQueryResult()
                q_res.indices.extend([-1] * request.k)
                q_res.distances.extend([float("inf")] * request.k)
                response.results.append(q_res)
            return response

        distances, indices = self.index.search(query, effective_k)
        response = faiss_pb2.SearchResponse()
        for q_idx in range(request.num_queries):
            q_res = faiss_pb2.SingleQueryResult()
            row_ids = indices[q_idx].tolist()
            row_dists = distances[q_idx].tolist()
            if effective_k < request.k:
                pad_len = request.k - effective_k
                row_ids.extend([-1] * pad_len)
                row_dists.extend([float("inf")] * pad_len)
            q_res.indices.extend(row_ids)
            q_res.distances.extend(row_dists)
            response.results.append(q_res)
        return response


def run_shard_server(vectors: np.ndarray, global_ids: np.ndarray, shard_id: int, dimension: int, port: int) -> None:
    """独立进程启动单个分片 gRPC 服务。"""
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=10))
    servicer = FaissShardServicer(vectors=vectors, global_ids=global_ids, dimension=dimension)
    faiss_pb2_grpc.add_FaissServiceServicer_to_server(servicer, server)
    server.add_insecure_port(f"[::]:{port}")
    server.start()
    print(f"[Shard {shard_id}] 已启动，监听端口 {port}，承载向量数: {servicer.index.ntotal}")
    try:
        server.wait_for_termination()
    except KeyboardInterrupt:
        server.stop(grace=2)


class DistributedFaissClient:
    """并发向多个分片 gRPC 节点发起查询并归并全局 Top-K 结果。"""

    def __init__(self, shard_addresses: list[str], timeout: float = 5.0):
        if not shard_addresses:
            raise ValueError("至少需要提供 1 个分片节点地址")
        self.shard_addresses = shard_addresses
        self.timeout = timeout
        self.channels = [grpc.insecure_channel(addr) for addr in shard_addresses]
        self.stubs = [faiss_pb2_grpc.FaissServiceStub(ch) for ch in self.channels]
        self._pool = futures.ThreadPoolExecutor(max_workers=len(self.stubs))

    def _query_single_stub(self, stub: faiss_pb2_grpc.FaissServiceStub, req: faiss_pb2.SearchRequest) -> faiss_pb2.SearchResponse:
        return stub.Search(req, timeout=self.timeout)

    def search(self, query_vectors: np.ndarray, k: int = 5) -> list[list[tuple[int, float]]]:
        """支持批量查询 (nq, d)，返回每个查询的 [(全局ID, 距离), ...]（长度 <= k）。"""
        q = np.ascontiguousarray(query_vectors, dtype=np.float32)
        if q.ndim == 1:
            q = q.reshape(1, -1)
        nq, dim = q.shape

        req = faiss_pb2.SearchRequest(
            query_bytes=q.tobytes(),
            num_queries=nq,
            dimension=dim,
            k=k,
        )

        # 并发扇出到所有分片
        future_to_addr = {
            self._pool.submit(self._query_single_stub, stub, req): addr
            for stub, addr in zip(self.stubs, self.shard_addresses)
        }

        per_query_candidates: list[list[tuple[float, int]]] = [[] for _ in range(nq)]
        for fut in futures.as_completed(future_to_addr):
            addr = future_to_addr[fut]
            resp = fut.result()
            for q_idx, q_res in enumerate(resp.results):
                for dist, gid in zip(q_res.distances, q_res.indices):
                    if gid != -1 and np.isfinite(dist):
                        per_query_candidates[q_idx].append((float(dist), int(gid)))

        final_results: list[list[tuple[int, float]]] = []
        for candidates in per_query_candidates:
            candidates.sort(key=lambda item: item[0])
            final_results.append([(gid, dist) for dist, gid in candidates[:k]])
        return final_results

    def close(self) -> None:
        self._pool.shutdown(wait=True)
        for ch in self.channels:
            ch.close()


def create_shards_with_global_ids(data: np.ndarray, num_shards: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """均匀切分向量库并保留每条向量对应的全局索引 ID。"""
    n = len(data)
    global_ids = np.arange(n, dtype=np.int64)
    splits = np.array_split(np.arange(n), num_shards)
    return [(data[idx], global_ids[idx]) for idx in splits]


def run_local_multiprocess_demo(dimension: int = 128, num_vectors: int = 10000, num_shards: int = 3, k: int = 5) -> None:
    """在单机上以独立子进程模拟多节点分片服务，并完成客户端并发检索。"""
    rng = np.random.default_rng(42)
    data = rng.random((num_vectors, dimension), dtype=np.float32)
    query_vector = rng.random((1, dimension), dtype=np.float32)
    base_port = 50051
    ports = [base_port + i for i in range(num_shards)]
    addresses = [f"127.0.0.1:{p}" for p in ports]

    shards = create_shards_with_global_ids(data, num_shards)
    processes: list[mp.Process] = []

    try:
        for shard_id, ((shard_vecs, shard_ids), port) in enumerate(zip(shards, ports)):
            proc = mp.Process(
                target=run_shard_server,
                args=(shard_vecs, shard_ids, shard_id, dimension, port),
                daemon=True,
            )
            proc.start()
            processes.append(proc)

        # 等待各 gRPC 端口就绪
        for addr in addresses:
            channel = grpc.insecure_channel(addr)
            grpc.channel_ready_future(channel).result(timeout=10.0)
            channel.close()

        client = DistributedFaissClient(shard_addresses=addresses, timeout=5.0)
        t0 = time.perf_counter()
        batch_results = client.search(query_vector, k=k)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        client.close()

        print(f"\n分布式并发检索完成（耗时 {elapsed_ms:.2f} ms），Top-{k} 结果 (全局ID, L2距离平方):")
        for rank, (gid, dist) in enumerate(batch_results[0], start=1):
            print(f"  排名 {rank}: 全局索引={gid}, 距离={dist:.6f}")
    finally:
        for proc in processes:
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="分布式 FAISS gRPC 检索服务")
    parser.add_argument("--mode", choices=["demo", "server", "client"], default="demo")
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--port", type=int, default=50051)
    parser.add_argument("--dimension", type=int, default=128)
    parser.add_argument("--addresses", type=str, default="127.0.0.1:50051,127.0.0.1:50052,127.0.0.1:50053")
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()

    if args.mode == "demo":
        run_local_multiprocess_demo(dimension=args.dimension, k=args.k)
    elif args.mode == "server":
        rng = np.random.default_rng(42 + args.shard_id)
        shard_vecs = rng.random((2000, args.dimension), dtype=np.float32)
        shard_ids = np.arange(args.shard_id * 2000, (args.shard_id + 1) * 2000, dtype=np.int64)
        run_shard_server(shard_vecs, shard_ids, args.shard_id, args.dimension, args.port)
    elif args.mode == "client":
        rng = np.random.default_rng(100)
        q = rng.random((1, args.dimension), dtype=np.float32)
        addrs = [x.strip() for x in args.addresses.split(",") if x.strip()]
        client = DistributedFaissClient(shard_addresses=addrs, timeout=5.0)
        try:
            res = client.search(q, k=args.k)
            print("查询结果 (全局ID, L2距离平方):", res[0])
        finally:
            client.close()
