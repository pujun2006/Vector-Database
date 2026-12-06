import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr


def generate_scenario_data(
    scenario: str = "low_dim",
    num_vectors: int = 200,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """根据场景生成数据库向量与查询向量。"""
    rng = np.random.default_rng(seed)
    if scenario == "low_dim":
        dim = 3
        database = rng.random((num_vectors, dim), dtype=np.float32)
        query = rng.random((1, dim), dtype=np.float32)
    elif scenario == "high_dim_dense":
        dim = 100
        database = rng.random((num_vectors, dim), dtype=np.float32)
        query = rng.random((1, dim), dtype=np.float32)
    elif scenario == "high_dim_sparse":
        dim = 100
        # 约 90% 元素置 0，模拟高维稀疏向量
        mask_db = rng.random((num_vectors, dim)) < 0.1
        mask_q = rng.random((1, dim)) < 0.1
        database = (rng.random((num_vectors, dim), dtype=np.float32) * mask_db)
        query = (rng.random((1, dim), dtype=np.float32) * mask_q)
    else:
        raise ValueError(f"不支持的场景类型: {scenario}")
    return database, query


def calculate_metrics(database: np.ndarray, query: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """计算查询向量到数据库各向量的欧氏距离与余弦相似度。"""
    euclidean_distances = cdist(query, database, metric="euclidean").reshape(-1)
    cosine_distances = cdist(query, database, metric="cosine").reshape(-1)
    # 零向量时 scipy 的 cosine 距离可能为 nan，安全置为 1.0（即相似度 0.0）
    cosine_distances = np.nan_to_num(cosine_distances, nan=1.0)
    cosine_similarities = np.clip(1.0 - cosine_distances, -1.0, 1.0)
    return euclidean_distances, cosine_similarities


def summarize_comparison(name: str, euc: np.ndarray, cos_sim: np.ndarray) -> None:
    rel_contrast = (euc.max() - euc.min()) / max(euc.min(), 1e-12)
    # 欧氏距离越小越近，余弦相似度越大越近；用 -cos_sim 对齐升序排名
    rank_corr = spearmanr(euc, -cos_sim).statistic
    print(f"=== {name} ===")
    print(f"欧氏距离: 均值={euc.mean():.4f}, 标准差={euc.std():.4f}, "
          f"范围=[{euc.min():.4f}, {euc.max():.4f}], 相对对比度={rel_contrast:.4f}")
    print(f"余弦相似度: 均值={cos_sim.mean():.4f}, 标准差={cos_sim.std():.4f}, "
          f"范围=[{cos_sim.min():.4f}, {cos_sim.max():.4f}]")
    print(f"欧氏距离与余弦相似度排序相关性 (Spearman): {rank_corr:.4f}\n")


if __name__ == "__main__":
    for sc, label in [
        ("low_dim", "低维稠密 (3维)"),
        ("high_dim_dense", "高维稠密 (100维)"),
        ("high_dim_sparse", "高维稀疏 (100维, 10%非零)"),
    ]:
        db, q = generate_scenario_data(sc, num_vectors=200, seed=42)
        euc, cos_sim = calculate_metrics(db, q)
        summarize_comparison(label, euc, cos_sim)
