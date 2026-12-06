import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score


def generate_vector_search_data(
    num_db: int = 1000,
    num_queries: int = 50,
    dim: int = 128,
    rel_threshold: float = 0.72,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, list[set[int]]]:
    """
    生成归一化向量库、查询向量，以及每条 Query 的真实相关向量集合（Ground Truth）。
    这里以全库余弦相似度 >= rel_threshold 作为“语义相关”的 Ground Truth 定义；
    在实际业务中，也可替换为人工标注或点击/转化日志对应的相关集合。
    """
    rng = np.random.default_rng(seed)

    db = rng.standard_normal((num_db, dim), dtype=np.float32)
    queries = rng.standard_normal((num_queries, dim), dtype=np.float32)

    # L2 归一化后，内积即等于余弦相似度
    db_norm = db / np.maximum(np.linalg.norm(db, axis=1, keepdims=True), 1e-12)
    q_norm = queries / np.maximum(np.linalg.norm(queries, axis=1, keepdims=True), 1e-12)

    # 全库相似度矩阵，形状: (num_queries, num_db)
    sim_matrix = q_norm @ db_norm.T

    ground_truth: list[set[int]] = []
    for i in range(num_queries):
        rel_indices = set(np.flatnonzero(sim_matrix[i] >= rel_threshold).tolist())
        ground_truth.append(rel_indices)

    return db_norm, q_norm, ground_truth


def retrieve_top_k(
    db_vectors: np.ndarray,
    query_vectors: np.ndarray,
    top_k: int = 10,
    noisy_ann_ratio: float = 0.15,
    seed: int = 42,
) -> list[list[int]]:
    """
    模拟向量检索返回 Top-K 索引列表（按相似度降序排列）。
    当 noisy_ann_ratio > 0 时，随机扰动部分候选分值以模拟近似最近邻（ANN）索引的误差；
    设为 0.0 时即为精确 Top-K 检索。
    """
    rng = np.random.default_rng(seed)
    scores = query_vectors @ db_vectors.T  # 越大越相似

    if noisy_ann_ratio > 0.0:
        noise = rng.normal(0.0, noisy_ann_ratio * 0.1, size=scores.shape).astype(np.float32)
        scores = scores + noise

    # argpartition 快速找出前 top_k 个元素，再在 top_k 内严格按分数降序排序
    part_idx = np.argpartition(-scores, kth=min(top_k - 1, scores.shape[1] - 1), axis=1)[:, :top_k]
    part_scores = np.take_along_axis(scores, part_idx, axis=1)
    order_within_k = np.argsort(-part_scores, axis=1)
    top_k_indices = np.take_along_axis(part_idx, order_within_k, axis=1)

    return [row.tolist() for row in top_k_indices]


def evaluate_topk_metrics(
    retrieved_lists: list[list[int]],
    ground_truth_sets: list[set[int]],
    k: int,
    num_db: int,
) -> dict[str, float]:
    """
    计算多条 Query 的 Top-K 精度、召回率、F1（宏平均与微平均）及 MRR@K。
    """
    precisions, recalls, f1s, reciprocal_ranks = [], [], [], []

    # 用于微平均（Micro）的全局二进制向量拼接
    all_true_bin = []
    all_pred_bin = []

    for pred_list, gt_set in zip(retrieved_lists, ground_truth_sets):
        pred_k = pred_list[:k]
        pred_set = set(pred_k)

        tp = len(pred_set & gt_set)
        fp = len(pred_set - gt_set)
        fn = len(gt_set - pred_set)

        p_i = tp / len(pred_k) if len(pred_k) > 0 else 0.0
        r_i = tp / len(gt_set) if len(gt_set) > 0 else 0.0
        f1_i = (2 * p_i * r_i / (p_i + r_i)) if (p_i + r_i) > 0 else 0.0

        precisions.append(p_i)
        recalls.append(r_i)
        f1s.append(f1_i)

        # MRR@K：第一个相关结果所在排名（1-based）的倒数
        rr_i = 0.0
        for rank_idx, doc_id in enumerate(pred_k, start=1):
            if doc_id in gt_set:
                rr_i = 1.0 / rank_idx
                break
        reciprocal_ranks.append(rr_i)

        # 构造单条 Query 在库上的 0/1 向量，便于演示 sklearn 的微平均口径
        y_true = np.zeros(num_db, dtype=np.int8)
        y_pred = np.zeros(num_db, dtype=np.int8)
        if gt_set:
            y_true[list(gt_set)] = 1
        if pred_set:
            y_pred[list(pred_set)] = 1
        all_true_bin.append(y_true)
        all_pred_bin.append(y_pred)

    y_true_concat = np.concatenate(all_true_bin)
    y_pred_concat = np.concatenate(all_pred_bin)

    micro_p = precision_score(y_true_concat, y_pred_concat, zero_division=0)
    micro_r = recall_score(y_true_concat, y_pred_concat, zero_division=0)
    micro_f1 = f1_score(y_true_concat, y_pred_concat, zero_division=0)

    return {
        f"Macro_Precision@{k}": float(np.mean(precisions)),
        f"Macro_Recall@{k}": float(np.mean(recalls)),
        f"Macro_F1@{k}": float(np.mean(f1s)),
        f"Micro_Precision@{k}": float(micro_p),
        f"Micro_Recall@{k}": float(micro_r),
        f"Micro_F1@{k}": float(micro_f1),
        f"MRR@{k}": float(np.mean(reciprocal_ranks)),
    }


if __name__ == "__main__":
    num_db = 1000
    k = 10

    db_vecs, q_vecs, gt_sets = generate_vector_search_data(
        num_db=num_db,
        num_queries=50,
        dim=128,
        rel_threshold=0.25,  # 随机正态向量在 128 维下余弦相似度较高值多在 0.25 左右，可根据实际数据调整
        seed=42,
    )

    # 模拟近似检索（ANN）返回 Top-K
    ann_results = retrieve_top_k(db_vecs, q_vecs, top_k=k, noisy_ann_ratio=0.3, seed=42)
    metrics = evaluate_topk_metrics(ann_results, gt_sets, k=k, num_db=num_db)

    print(f"评估结果 (Top-{k}):")
    for metric_name, val in metrics.items():
        print(f"  {metric_name}: {val:.4f}")
