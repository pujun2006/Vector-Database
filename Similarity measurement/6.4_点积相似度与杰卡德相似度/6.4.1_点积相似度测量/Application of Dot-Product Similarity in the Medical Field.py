import numpy as np


def generate_patient_treatment_data(
    patient_count: int,
    treatment_count: int,
    dimensions: int,
    normalize: bool = False,
    severity_or_weight_scale: float = 1.5,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """
    生成患者特征向量和治疗方案特征向量。
    - normalize=False：保留原始特征量级，并对部分高权重方案/高强度患者特征放大，
      体现点积对“特征方向对齐 + 强度/权重模长”的双重刻画。
    - normalize=True：按行做 L2 归一化，此时点积数值等价于余弦相似度。
    """
    if patient_count <= 0 or treatment_count <= 0 or dimensions <= 0:
        raise ValueError("patient_count、treatment_count 和 dimensions 必须为正整数")

    rng = np.random.default_rng(seed)
    patients = rng.random((patient_count, dimensions), dtype=np.float64)
    treatments = rng.random((treatment_count, dimensions), dtype=np.float64)

    if normalize:
        p_norms = np.linalg.norm(patients, axis=1, keepdims=True)
        t_norms = np.linalg.norm(treatments, axis=1, keepdims=True)
        patients = np.divide(patients, p_norms, out=np.zeros_like(patients), where=p_norms > 1e-12)
        treatments = np.divide(treatments, t_norms, out=np.zeros_like(treatments), where=t_norms > 1e-12)
    else:
        # 模拟部分治疗方案在核心维度上具有更高针对强度/权重
        focused_count = max(1, treatment_count // 4)
        t_scales = np.ones((treatment_count, 1), dtype=np.float64)
        t_scales[:focused_count] = severity_or_weight_scale
        treatments = treatments * t_scales

    return patients, treatments


def calculate_patient_treatment_scores(patients: np.ndarray, treatments: np.ndarray) -> np.ndarray:
    """
    计算患者与所有治疗方案的点积相似度矩阵: score(p, t) = p · t
    返回形状为 (patient_count, treatment_count) 的矩阵。
    """
    p_mat = np.asarray(patients, dtype=np.float64)
    t_mat = np.asarray(treatments, dtype=np.float64)

    if p_mat.ndim != 2 or t_mat.ndim != 2:
        raise ValueError("patients 和 treatments 必须是二维矩阵")
    if p_mat.shape[1] != t_mat.shape[1]:
        raise ValueError(f"患者与治疗方案特征维度不一致: {p_mat.shape[1]} vs {t_mat.shape[1]}")

    return p_mat @ t_mat.T


def generate_treatment_recommendations(
    scores: np.ndarray,
    top_k: int = 3,
    contraindication_mask: np.ndarray | None = None,
) -> dict[str, list[tuple[int, float]]]:
    """
    根据点积相似度矩阵为每位患者生成 Top-K 候选治疗方案。
    支持传入 contraindication_mask（布尔矩阵，True 表示存在禁忌/不适用，需屏蔽）。
    """
    score_mat = np.asarray(scores, dtype=np.float64)
    if score_mat.ndim != 2:
        raise ValueError("scores 必须是二维得分矩阵")
    if top_k <= 0:
        raise ValueError("top_k 必须为正整数")

    working_scores = score_mat.copy()
    if contraindication_mask is not None:
        mask = np.asarray(contraindication_mask, dtype=bool)
        if mask.shape != working_scores.shape:
            raise ValueError(f"contraindication_mask 形状 {mask.shape} 与 scores {working_scores.shape} 不匹配")
        working_scores[mask] = -np.inf

    k = min(top_k, working_scores.shape[1])
    recommendations: dict[str, list[tuple[int, float]]] = {}

    for patient_idx, patient_scores in enumerate(working_scores):
        top_indices = np.argsort(patient_scores)[-k:][::-1]
        recommendations[f"Patient_{patient_idx + 1}"] = [
            (int(t_idx), float(patient_scores[t_idx])) for t_idx in top_indices
        ]

    return recommendations


if __name__ == "__main__":
    PATIENT_COUNT = 5
    TREATMENT_COUNT = 8
    DIMENSIONS = 6
    TOP_K = 3

    feature_names = [f"Feature_{i + 1}" for i in range(DIMENSIONS)]

    # 1. 原始点积匹配（保留特征量级与方案权重信号）
    patients_raw, treatments_raw = generate_patient_treatment_data(
        patient_count=PATIENT_COUNT,
        treatment_count=TREATMENT_COUNT,
        dimensions=DIMENSIONS,
        normalize=False,
        severity_or_weight_scale=1.5,
        seed=42,
    )
    scores_raw = calculate_patient_treatment_scores(patients_raw, treatments_raw)

    # 模拟禁忌/不适用过滤（例如 Patient_1 对 Treatment 0 存在禁忌）
    contra_mask = np.zeros_like(scores_raw, dtype=bool)
    contra_mask[0, 0] = True
    recs_raw = generate_treatment_recommendations(
        scores_raw, top_k=TOP_K, contraindication_mask=contra_mask
    )

    # 2. 归一化点积匹配（数值等价于余弦相似度，仅看特征方向比例）
    patients_norm, treatments_norm = generate_patient_treatment_data(
        patient_count=PATIENT_COUNT,
        treatment_count=TREATMENT_COUNT,
        dimensions=DIMENSIONS,
        normalize=True,
        seed=42,
    )
    scores_norm = calculate_patient_treatment_scores(patients_norm, treatments_norm)
    recs_norm = generate_treatment_recommendations(scores_norm, top_k=TOP_K)

    print("特征维度:", feature_names)
    print("\n【原始点积打分（含禁忌过滤）】Top-3 方案:")
    for patient, recs in recs_raw.items():
        formatted = ", ".join([f"Plan_{idx}(score={val:.4f})" for idx, val in recs])
        print(f"  {patient}: {formatted}")

    print("\n【归一化点积 / 余弦相似度】Top-3 方案:")
    for patient, recs in recs_norm.items():
        formatted = ", ".join([f"Plan_{idx}(cos={val:.4f})" for idx, val in recs])
        print(f"  {patient}: {formatted}")
