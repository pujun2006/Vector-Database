from pathlib import Path
import numpy as np
from PIL import Image
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


# -------------------------------
# 1. 文本与图像特征提取
# -------------------------------
def extract_text_embeddings(
    documents: list[str],
    n_components: int = 8,
    max_features: int = 200,
    seed: int = 42,
) -> np.ndarray:
    """基于 TF-IDF 与 SVD 提取归一化文本向量，形状为 (N, D)。"""
    if not documents:
        return np.empty((0, 0), dtype=np.float64)

    vectorizer = TfidfVectorizer(max_features=max_features)
    tfidf_mat = vectorizer.fit_transform(documents)

    # TruncatedSVD 的 n_components 必须严格小于特征矩阵行数
    max_valid_dim = min(tfidf_mat.shape[0] - 1, tfidf_mat.shape[1])
    if max_valid_dim < 1:
        dense_norm = normalize(tfidf_mat.toarray().astype(np.float64), norm="l2")
        return dense_norm

    dim = min(n_components, max_valid_dim)
    svd = TruncatedSVD(n_components=dim, random_state=seed)
    reduced = svd.fit_transform(tfidf_mat)
    return normalize(reduced.astype(np.float64), norm="l2")


def extract_image_embeddings_from_paths(
    image_paths: list[str | Path],
    resize_shape: tuple[int, int] = (32, 32),
) -> np.ndarray:
    """
    从真实图像路径读取 RGB 像素并生成归一化视觉特征向量（轻量原型特征）。
    生产场景可替换为 CNN / ViT / CLIP 等深度视觉编码器输出。
    """
    if not image_paths:
        return np.empty((0, resize_shape[0] * resize_shape[1] * 3), dtype=np.float64)

    feats: list[np.ndarray] = []
    for p in image_paths:
        with Image.open(p) as img:
            rgb = img.convert("RGB").resize(resize_shape)
            arr = np.asarray(rgb, dtype=np.float64).reshape(-1) / 255.0
            feats.append(arr)

    return normalize(np.vstack(feats), norm="l2")


def generate_synthetic_image_embeddings(
    num_images: int = 20,
    dimensions: int = 16,
    seed: int = 42,
) -> np.ndarray:
    """生成零均值并 L2 归一化的模拟图像嵌入向量，适合余弦相似度检索。"""
    rng = np.random.default_rng(seed)
    raw = rng.standard_normal((num_images, dimensions))
    return normalize(raw, norm="l2")


# -------------------------------
# 2. 多表余弦 LSH 索引类
# -------------------------------
class CosineLSH:
    """基于随机超平面与多哈希表的余弦相似度近似检索索引。"""

    def __init__(
        self,
        dimensions: int,
        num_hashes: int = 6,
        num_tables: int = 4,
        seed: int = 42,
    ) -> None:
        if dimensions <= 0:
            raise ValueError("dimensions 必须为正整数")
        if not (1 <= num_hashes <= 62):
            raise ValueError("num_hashes 必须在 1 到 62 之间")
        if num_tables <= 0:
            raise ValueError("num_tables 必须为正整数")

        self.dimensions = dimensions
        self.num_hashes = num_hashes
        self.num_tables = num_tables

        rng = np.random.default_rng(seed)
        # 形状: (num_tables, num_hashes, dimensions)
        self.planes = rng.standard_normal((num_tables, num_hashes, dimensions))
        self.bit_weights = 1 << np.arange(num_hashes, dtype=np.int64)
        self.tables: list[dict[int, list[int]]] = [{} for _ in range(num_tables)]
        self.vectors: np.ndarray | None = None

    def _hash_batch(self, vectors: np.ndarray, table_idx: int) -> np.ndarray:
        """批量计算单张表中所有向量的整型桶键，形状 (N,)。"""
        proj = vectors @ self.planes[table_idx].T  # (N, K)
        bits = (proj > 0.0).astype(np.int64)
        return bits @ self.bit_weights

    def _hash_single(self, vector: np.ndarray, table_idx: int) -> int:
        """计算单个向量在指定哈希表中的整型桶键。"""
        proj = self.planes[table_idx] @ vector  # (K,)
        bits = (proj > 0.0).astype(np.int64)
        return int(bits @ self.bit_weights)

    def fit(self, vectors: np.ndarray) -> None:
        """构建多表哈希桶索引。"""
        mat = np.asarray(vectors, dtype=np.float64)
        if mat.ndim != 2 or mat.shape[1] != self.dimensions:
            raise ValueError(f"向量形状应为 (N, {self.dimensions})，实际为 {mat.shape}")

        self.vectors = normalize(mat, norm="l2")
        self.tables = [{} for _ in range(self.num_tables)]

        for t in range(self.num_tables):
            bucket_ids = self._hash_batch(self.vectors, t).tolist()
            table = self.tables[t]
            for idx, b_id in enumerate(bucket_ids):
                table.setdefault(b_id, []).append(idx)

    def query(
        self,
        query_vector: np.ndarray,
        top_k: int = 5,
        fallback_all_if_empty: bool = True,
    ) -> tuple[list[tuple[int, float]], int]:
        """
        查询与 query_vector 最相似的 Top-K 条目。
        返回: ([(索引, 余弦相似度), ...], 候选集总数)
        """
        if self.vectors is None:
            raise RuntimeError("请先调用 fit() 构建索引")

        q = np.asarray(query_vector, dtype=np.float64).reshape(-1)
        if q.shape[0] != self.dimensions:
            raise ValueError(f"查询向量维度应为 {self.dimensions}，实际为 {q.shape[0]}")

        q_norm = np.linalg.norm(q)
        q_unit = q / q_norm if q_norm > 1e-12 else q

        candidate_set: set[int] = set()
        for t in range(self.num_tables):
            b_id = self._hash_single(q_unit, t)
            candidate_set.update(self.tables[t].get(b_id, ()))

        if not candidate_set and fallback_all_if_empty:
            cand_indices = np.arange(len(self.vectors), dtype=np.int64)
        elif not candidate_set:
            return [], 0
        else:
            cand_indices = np.fromiter(candidate_set, dtype=np.int64)

        cand_vecs = self.vectors[cand_indices]
        # 向量已做 L2 归一化，点积即余弦相似度
        sims = cand_vecs @ q_unit
        order = np.argsort(-sims)[:top_k]

        ranked = [(int(cand_indices[i]), float(sims[i])) for i in order]
        return ranked, int(len(cand_indices))


# -------------------------------
# 3. 检索演示与结果打印
# -------------------------------
def print_retrieval_results(
    title: str,
    lsh: CosineLSH,
    query_vec: np.ndarray,
    labels: list[str],
    top_k: int = 5,
) -> None:
    results, cand_count = lsh.query(query_vec, top_k=top_k, fallback_all_if_empty=True)
    print(f"=== {title}（候选集大小: {cand_count}/{len(labels)}）===")
    for rank, (idx, sim) in enumerate(results, start=1):
        print(f"  Top {rank}: 索引={idx} | 相似度={sim:.4f} | 标签={labels[idx]}")


if __name__ == "__main__":
    # 文本检索示例
    documents = [
        "apple banana orange fruit",
        "cat dog elephant pet",
        "car bus train subway",
        "coffee tea water drink",
        "python java cplusplus code",
        "rose lily tulip flower",
        "sun moon stars sky",
        "pen pencil eraser stationery",
        "chair table desk furniture",
        "lamp fan bulb lighting",
    ]
    text_vecs = extract_text_embeddings(documents, n_components=6, seed=42)
    text_lsh = CosineLSH(dimensions=text_vecs.shape[1], num_hashes=4, num_tables=5, seed=42)
    text_lsh.fit(text_vecs)

    print_retrieval_results(
        title="文本检索（查询第 3 条：交通工具）",
        lsh=text_lsh,
        query_vec=text_vecs[2],
        labels=documents,
        top_k=5,
    )

    # 图像检索示例（使用模拟嵌入；如有本地图片，可改用 extract_image_embeddings_from_paths）
    num_imgs, img_dim = 20, 16
    image_vecs = generate_synthetic_image_embeddings(num_images=num_imgs, dimensions=img_dim, seed=42)
    image_labels = [f"Image_{i:02d}" for i in range(num_imgs)]

    image_lsh = CosineLSH(dimensions=img_dim, num_hashes=5, num_tables=5, seed=42)
    image_lsh.fit(image_vecs)

    # 构造与 Image_04 接近的查询向量（叠加轻微噪声后归一化）
    rng = np.random.default_rng(99)
    query_img_vec = normalize((image_vecs[4] + 0.08 * rng.standard_normal(img_dim)).reshape(1, -1))[0]

    print()
    print_retrieval_results(
        title="图像检索（查询近似 Image_04）",
        lsh=image_lsh,
        query_vec=query_img_vec,
        labels=image_labels,
        top_k=5,
    )
