import time
import numpy as np
from sklearn.neighbors import KDTree, BallTree

try:
    import cupy as cp
    HAS_CUPY = cp.cuda.runtime.getDeviceCount() > 0
except Exception:
    cp = None
    HAS_CUPY = False


# -------------------------------
# 1. 数据管理模块
# -------------------------------
def generate_user_and_ad_data(user_count, ad_count, dimensions, seed=42):
    """
    随机生成用户画像向量和广告向量
    """
    rng = np.random.default_rng(seed)
    users = rng.random((user_count, dimensions), dtype=np.float32)
    ads = rng.random((ad_count, dimensions), dtype=np.float32)
    return users, ads


def normalize_rows(data, eps=1e-12):
    """
    对二维矩阵按行做 L2 归一化（CPU）
    """
    norms = np.linalg.norm(data, axis=1, keepdims=True)
    return data / np.maximum(norms, eps)


# -------------------------------
# 2. CPU 检索模块（KDTree / BallTree）
# -------------------------------
def search_by_tree(users_norm, ads_norm, k=5, tree_type="kd_tree"):
    """
    使用 KDTree 或 BallTree 检索 Top-K 最相似广告
    注：对已做 L2 归一化的向量，欧氏距离与余弦相似度严格单调相关。
    """
    if tree_type == "kd_tree":
        tree = KDTree(ads_norm, metric="euclidean")
    elif tree_type == "ball_tree":
        tree = BallTree(ads_norm, metric="euclidean")
    else:
        raise ValueError(f"Unsupported tree_type: {tree_type}")

    # 批量查询所有用户，返回形状均为 (user_count, k)
    _, indices = tree.query(users_norm, k=k)
    return {f"User {i + 1}": indices[i] for i in range(len(users_norm))}


# -------------------------------
# 3. GPU 批量加速模块
# -------------------------------
class GPUAdMatcher:
    """
    广告向量常驻 GPU 显存，支持批量用户余弦相似度计算与 Top-K 筛选
    """
    def __init__(self, ads_norm, eps=1e-12):
        if not HAS_CUPY:
            raise RuntimeError("未检测到可用的 CUDA GPU 或 CuPy，无法初始化 GPUAdMatcher。")
        self.eps = eps
        # 广告向量一次性上传并常驻显存，转置为 (dimensions, ad_count) 便于矩阵乘法
        self.ads_norm_gpu = cp.asarray(ads_norm, dtype=cp.float32)
        self.ads_T_gpu = cp.ascontiguousarray(self.ads_norm_gpu.T)

    def warmup(self, dimensions, k=5):
        """
        预热 GPU 内核，避免首次调用编译/初始化污染基准测试
        """
        dummy_users = cp.ones((min(32, 128), dimensions), dtype=cp.float32)
        dummy_users /= cp.maximum(cp.linalg.norm(dummy_users, axis=1, keepdims=True), self.eps)
        _ = self._topk_from_users_gpu(dummy_users, k=k)
        cp.cuda.Stream.null.synchronize()

    def _topk_from_users_gpu(self, users_norm_gpu, k=5):
        """
        在 GPU 上计算 (user_count, ad_count) 余弦相似度矩阵并提取 Top-K 索引
        """
        ad_count = self.ads_norm_gpu.shape[0]
        k_eff = min(k, ad_count)

        # 已归一化的向量点积即余弦相似度：shape = (user_count, ad_count)
        sim_matrix = cp.matmul(users_norm_gpu, self.ads_T_gpu)

        # 先用 argpartition 在 O(N) 级别筛出前 k_eff 个候选，再在 k_eff 内精确排序
        part_indices = cp.argpartition(-sim_matrix, kth=k_eff - 1, axis=1)[:, :k_eff]
        part_scores = cp.take_along_axis(sim_matrix, part_indices, axis=1)
        order_in_part = cp.argsort(-part_scores, axis=1)
        top_indices = cp.take_along_axis(part_indices, order_in_part, axis=1)
        return top_indices

    def recommend_batch(self, users_norm, k=5, batch_size=1024):
        """
        分批将用户向量送入 GPU 计算，防止超大用户批次撑爆显存
        """
        users_norm_gpu = cp.asarray(users_norm, dtype=cp.float32)
        norms = cp.linalg.norm(users_norm_gpu, axis=1, keepdims=True)
        users_norm_gpu = users_norm_gpu / cp.maximum(norms, self.eps)

        user_count = users_norm_gpu.shape[0]
        all_top_indices = []

        for start in range(0, user_count, batch_size):
            end = min(start + batch_size, user_count)
            batch_top = self._topk_from_users_gpu(users_norm_gpu[start:end], k=k)
            all_top_indices.append(cp.asnumpy(batch_top))

        cp.cuda.Stream.null.synchronize()
        merged = np.vstack(all_top_indices)
        return {f"User {i + 1}": merged[i] for i in range(user_count)}


# -------------------------------
# 4. 统一推荐接口
# -------------------------------
def recommend_ads(users, ads, k=5, method="gpu", gpu_matcher=None, batch_size=1024):
    users_norm = normalize_rows(users)
    ads_norm = normalize_rows(ads)

    if method in ("kd_tree", "ball_tree"):
        return search_by_tree(users_norm, ads_norm, k=k, tree_type=method)
    elif method == "gpu":
        matcher = gpu_matcher if gpu_matcher is not None else GPUAdMatcher(ads_norm)
        return matcher.recommend_batch(users_norm, k=k, batch_size=batch_size)
    else:
        raise ValueError(f"Unsupported method: {method}")


# -------------------------------
# 主程序：放大规模以体现真实分发差异
# -------------------------------
if __name__ == "__main__":
    # 提升数据量级，模拟批量用户请求 + 候选广告池（可根据本机显存调整）
    user_count = 2000
    ad_count = 100000
    dimensions = 128
    top_k = 5

    users, ads = generate_user_and_ad_data(user_count, ad_count, dimensions)
    ads_norm = normalize_rows(ads)

    # 1. KDTree
    t0 = time.perf_counter()
    kd_recs = recommend_ads(users, ads, k=top_k, method="kd_tree")
    kd_time = time.perf_counter() - t0

    # 2. BallTree
    t0 = time.perf_counter()
    ball_recs = recommend_ads(users, ads, k=top_k, method="ball_tree")
    ball_time = time.perf_counter() - t0

    print(f"KDTree 耗时 ({user_count} 用户 x {ad_count} 广告, {dimensions} 维): {kd_time:.4f}s")
    print(f"BallTree 耗时 ({user_count} 用户 x {ad_count} 广告, {dimensions} 维): {ball_time:.4f}s")

    # 3. GPU 批量加速（广告向量常驻显存 + 预热）
    if HAS_CUPY:
        matcher = GPUAdMatcher(ads_norm)
        matcher.warmup(dimensions=dimensions, k=top_k)

        t0 = time.perf_counter()
        gpu_recs = recommend_ads(users, ads, k=top_k, method="gpu", gpu_matcher=matcher, batch_size=1024)
        gpu_time = time.perf_counter() - t0

        print(f"GPU 批量矩阵耗时 ({user_count} 用户 x {ad_count} 广告, {dimensions} 维): {gpu_time:.4f}s")
        print("User 1 Top-5 (GPU):", gpu_recs["User 1"])
        print("User 1 Top-5 (KDTree):", kd_recs["User 1"])
    else:
        print("当前环境无可用 GPU/CuPy，跳过 GPU 加速基准测试。")
