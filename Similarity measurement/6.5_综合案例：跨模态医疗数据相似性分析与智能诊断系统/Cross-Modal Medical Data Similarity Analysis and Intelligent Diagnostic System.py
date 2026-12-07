import faiss
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import BallTree


class MultimodalMedicalDiagnosticSystem:
    """
    跨模态医疗数据相似性分析与智能辅助诊断原型：
    1. 分别编码文本、影像、基因特征并投影到统一维度空间；
    2. 支持单模态检索与跨模态联合相似性检索；
    3. 基于 Top-K 相似病例进行加权诊断推理与证据解释。
    """

    def __init__(self, shared_dim: int = 64, modal_weights: tuple[float, float, float] = (0.4, 0.35, 0.25)):
        self.shared_dim = shared_dim
        weights = np.array(modal_weights, dtype=np.float32)
        self.modal_weights = weights / np.sum(weights)

        self.vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 2))
        self.text_proj: np.ndarray | None = None
        self.image_proj: np.ndarray | None = None
        self.gene_proj: np.ndarray | None = None

        self.patient_ids: list[str] = []
        self.diagnoses: list[str] = []
        self.fused_embeddings: np.ndarray | None = None
        self.text_embeddings: np.ndarray | None = None
        self.image_embeddings: np.ndarray | None = None
        self.gene_embeddings: np.ndarray | None = None
        self.gene_binary: np.ndarray | None = None
        self.joint_index: faiss.IndexFlatIP | None = None

    @staticmethod
    def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / np.maximum(norms, 1e-12)

    def _init_projections(self, text_dim: int, image_dim: int, gene_dim: int, seed: int = 42) -> None:
        rng = np.random.default_rng(seed)
        self.text_proj = rng.normal(0.0, 1.0 / np.sqrt(max(text_dim, 1)), size=(text_dim, self.shared_dim)).astype(np.float32)
        self.image_proj = rng.normal(0.0, 1.0 / np.sqrt(max(image_dim, 1)), size=(image_dim, self.shared_dim)).astype(np.float32)
        self.gene_proj = rng.normal(0.0, 1.0 / np.sqrt(max(gene_dim, 1)), size=(gene_dim, self.shared_dim)).astype(np.float32)

    def fit_reference_database(
        self,
        patient_ids: list[str],
        text_data: list[str],
        image_features: np.ndarray,
        gene_data: np.ndarray,
        diagnoses: list[str],
        seed: int = 42,
    ) -> None:
        """构建历史确诊病例的跨模态向量库与检索索引。"""
        self.patient_ids = patient_ids
        self.diagnoses = diagnoses

        tfidf_mat = self.vectorizer.fit_transform(text_data).toarray().astype(np.float32)
        img_mat = np.asarray(image_features, dtype=np.float32)
        gene_mat = np.asarray(gene_data, dtype=np.float32)

        self._init_projections(tfidf_mat.shape[1], img_mat.shape[1], gene_mat.shape[1], seed=seed)

        self.text_embeddings = self._l2_normalize(tfidf_mat @ self.text_proj)
        self.image_embeddings = self._l2_normalize(img_mat @ self.image_proj)
        self.gene_embeddings = self._l2_normalize(gene_mat @ self.gene_proj)

        # 保留二值基因谱用于汉明距离精细核查
        self.gene_binary = (gene_mat > 0.5).astype(np.uint8)

        w_t, w_i, w_g = self.modal_weights
        fused = np.concatenate(
            [w_t * self.text_embeddings, w_i * self.image_embeddings, w_g * self.gene_embeddings],
            axis=1,
        ).astype(np.float32)
        self.fused_embeddings = self._l2_normalize(fused)

        self.joint_index = faiss.IndexFlatIP(self.fused_embeddings.shape[1])
        self.joint_index.add(self.fused_embeddings)

    def transform_query(
        self,
        text_data: list[str],
        image_features: np.ndarray,
        gene_data: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """将待诊断患者的多模态数据映射到同一共享空间。"""
        if self.text_proj is None or self.image_proj is None or self.gene_proj is None:
            raise RuntimeError("请先调用 fit_reference_database 构建参考病例库。")

        tfidf_mat = self.vectorizer.transform(text_data).toarray().astype(np.float32)
        img_mat = np.asarray(image_features, dtype=np.float32)
        gene_mat = np.asarray(gene_data, dtype=np.float32)

        q_text = self._l2_normalize(tfidf_mat @ self.text_proj)
        q_img = self._l2_normalize(img_mat @ self.image_proj)
        q_gene = self._l2_normalize(gene_mat @ self.gene_proj)
        q_gene_bin = (gene_mat > 0.5).astype(np.uint8)

        w_t, w_i, w_g = self.modal_weights
        q_fused = self._l2_normalize(
            np.concatenate([w_t * q_text, w_i * q_img, w_g * q_gene], axis=1).astype(np.float32)
        )
        return q_fused, q_text, q_img, q_gene, q_gene_bin

    def diagnose(
        self,
        text_data: list[str],
        image_features: np.ndarray,
        gene_data: np.ndarray,
        top_k: int = 3,
    ) -> list[dict]:
        """
        执行跨模态相似病例检索，并输出候选诊断概率与相似证据。
        """
        if self.joint_index is None:
            raise RuntimeError("检索索引尚未初始化。")

        q_fused, q_text, q_img, q_gene, q_gene_bin = self.transform_query(text_data, image_features, gene_data)
        k_actual = min(top_k, len(self.patient_ids))
        scores, indices = self.joint_index.search(q_fused, k=k_actual)

        ball_tree = BallTree(self.gene_binary, metric="hamming")
        hamming_dists, _ = ball_tree.query(q_gene_bin, k=k_actual)

        results = []
        for idx_row in range(len(text_data)):
            sim_scores = np.clip(scores[idx_row], 0.0, 1.0)
            neighbor_indices = indices[idx_row]

            # 各模态分项余弦相似度，便于临床可解释性分析
            text_sims = cosine_similarity(q_text[idx_row : idx_row + 1], self.text_embeddings[neighbor_indices])[0]
            img_sims = cosine_similarity(q_img[idx_row : idx_row + 1], self.image_embeddings[neighbor_indices])[0]
            gene_sims = cosine_similarity(q_gene[idx_row : idx_row + 1], self.gene_embeddings[neighbor_indices])[0]

            # 基于相似度的加权诊断投票
            diagnosis_weights: dict[str, float] = {}
            evidence = []
            for rank, ref_idx in enumerate(neighbor_indices):
                diag = self.diagnoses[ref_idx]
                w = float(sim_scores[rank]) + 1e-4
                diagnosis_weights[diag] = diagnosis_weights.get(diag, 0.0) + w
                evidence.append(
                    {
                        "ref_patient_id": self.patient_ids[ref_idx],
                        "diagnosis": diag,
                        "joint_similarity": round(float(sim_scores[rank]), 4),
                        "text_sim": round(float(text_sims[rank]), 4),
                        "image_sim": round(float(img_sims[rank]), 4),
                        "gene_sim": round(float(gene_sims[rank]), 4),
                        "gene_hamming_dist": round(float(hamming_dists[idx_row][rank]), 4),
                    }
                )

            total_w = sum(diagnosis_weights.values())
            ranked_diagnoses = sorted(
                (
                    {"diagnosis": label, "confidence": round(weight / total_w, 4)}
                    for label, weight in diagnosis_weights.items()
                ),
                key=lambda item: item["confidence"],
                reverse=True,
            )

            results.append(
                {
                    "query_text": text_data[idx_row],
                    "recommended_diagnosis": ranked_diagnoses[0]["diagnosis"],
                    "confidence": ranked_diagnoses[0]["confidence"],
                    "candidates": ranked_diagnoses,
                    "similar_cases": evidence,
                }
            )

        return results


def run_demo() -> None:
    rng = np.random.default_rng(42)

    # 1. 历史确诊病例库（6 例，包含两类典型模式）
    ref_ids = ["P001", "P002", "P003", "P004", "P005", "P006"]
    ref_texts = [
        "患者主诉剧烈头痛、恶心伴畏光，间歇性视力模糊",
        "患者报告持续头痛和恶心，颈部轻度僵硬，无发热",
        "患者描述视力模糊伴随搏动性头痛及恶心症状",
        "患者有发烧、咽喉痛、咳嗽及全身乏力症状",
        "患者持续低热、喉咙痛、扁桃体红肿伴干咳",
        "患者突发高热、咽痛、肌肉酸痛与呼吸道不适",
    ]
    # 模拟影像特征（前 3 例偏向脑部/神经影像特征，后 3 例偏向肺部/感染影像特征）
    ref_images = np.vstack(
        [
            rng.normal(loc=1.0, scale=0.15, size=(3, 128)),
            rng.normal(loc=-1.0, scale=0.15, size=(3, 128)),
        ]
    ).astype(np.float32)

    # 模拟基因表达特征（前 3 例特定通路高表达，后 3 例炎症通路高表达）
    ref_genes = np.zeros((6, 100), dtype=np.float32)
    ref_genes[:3, :50] = rng.uniform(0.6, 1.0, size=(3, 50))
    ref_genes[:3, 50:] = rng.uniform(0.0, 0.3, size=(3, 50))
    ref_genes[3:, :50] = rng.uniform(0.0, 0.3, size=(3, 50))
    ref_genes[3:, 50:] = rng.uniform(0.6, 1.0, size=(3, 50))

    ref_diagnoses = [
        "偏头痛/颅内压评估",
        "偏头痛/颅内压评估",
        "偏头痛/颅内压评估",
        "急性上呼吸道感染",
        "急性上呼吸道感染",
        "急性上呼吸道感染",
    ]

    system = MultimodalMedicalDiagnosticSystem(shared_dim=64, modal_weights=(0.4, 0.35, 0.25))
    system.fit_reference_database(
        patient_ids=ref_ids,
        text_data=ref_texts,
        image_features=ref_images,
        gene_data=ref_genes,
        diagnoses=ref_diagnoses,
        seed=42,
    )

    # 2. 待诊断新患者数据
    query_texts = [
        "患者主诉头痛和恶心，伴有视力模糊",
        "患者有发烧和喉咙痛的症状，伴轻微咳嗽",
    ]
    query_images = np.vstack(
        [
            rng.normal(loc=1.0, scale=0.15, size=(1, 128)),
            rng.normal(loc=-1.0, scale=0.15, size=(1, 128)),
        ]
    ).astype(np.float32)
    query_genes = np.zeros((2, 100), dtype=np.float32)
    query_genes[0, :50] = rng.uniform(0.6, 1.0, size=50)
    query_genes[1, 50:] = rng.uniform(0.6, 1.0, size=50)

    # 3. 跨模态检索与辅助诊断
    predictions = system.diagnose(query_texts, query_images, query_genes, top_k=3)
    for idx, item in enumerate(predictions, start=1):
        print(f"=== 新患者 {idx}: {item['query_text']} ===")
        print(f"推荐辅助诊断: {item['recommended_diagnosis']} (加权置信度: {item['confidence']:.2%})")
        print("候选诊断分布:", item["candidates"])
        print("Top-K 相似病例证据:")
        for ev in item["similar_cases"]:
            print(
                f"  - 病例 {ev['ref_patient_id']} [{ev['diagnosis']}]: "
                f"联合相似度={ev['joint_similarity']:.4f} "
                f"(文本={ev['text_sim']:.4f}, 影像={ev['image_sim']:.4f}, 基因={ev['gene_sim']:.4f}, "
                f"基因汉明距离={ev['gene_hamming_dist']:.4f})"
            )
        print()


if __name__ == "__main__":
    run_demo()
