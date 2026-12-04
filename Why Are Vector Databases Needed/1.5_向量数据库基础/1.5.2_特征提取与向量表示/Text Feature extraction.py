import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

try:
    import jieba
    HAS_JIEBA = True
except ImportError:
    HAS_JIEBA = False


def chinese_tokenizer(text: str) -> list[str]:
    """中文分词函数：优先使用 jieba 分词，不可用时回退为过滤空白后的单字列表。"""
    if HAS_JIEBA:
        tokens = [tok.strip() for tok in jieba.lcut(text) if tok.strip()]
    else:
        tokens = [ch for ch in text if not ch.isspace()]
    return tokens


def print_similarity_matrix(title: str, matrix: np.ndarray, labels: list[str]) -> None:
    """格式化打印相似度矩阵。"""
    print(f"\n{title}：")
    header = "索引\\文本 | " + " | ".join(f"句{i + 1}" for i in range(len(labels)))
    print(header)
    print("-" * len(header))
    for i, row in enumerate(matrix):
        row_str = "  ".join(f"{val:6.4f}" for val in row)
        print(f"句{i + 1} ({labels[i][:4]}..) | {row_str}")


def main() -> None:
    # 示例中文文本数据
    documents = [
        "猫喜欢晒太阳",
        "狗是人类最好的朋友",
        "猫和狗是常见的宠物",
        "宠物给人带来快乐",
    ]

    # -------------------------------
    # 方法 1：使用分词 + TF-IDF 提取稀疏词法特征
    # -------------------------------
    tfidf_vectorizer = TfidfVectorizer(
        tokenizer=chinese_tokenizer,
        token_pattern=None,  # 自定义 tokenizer 时需显式关闭默认正则分词
        lowercase=False,
    )
    tfidf_matrix = tfidf_vectorizer.fit_transform(documents)

    print("【方法 1：TF-IDF 稀疏特征】")
    print("特征矩阵形状：", tfidf_matrix.shape)
    print("特征词表：", tfidf_vectorizer.get_feature_names_out().tolist())
    print("特征矩阵（稠密视图）：\n", np.round(tfidf_matrix.toarray(), 4))

    # -------------------------------
    # 方法 2：使用适配中文的 Sentence-BERT 提取稠密语义特征
    # -------------------------------
    # 可按需替换为中文专用模型，例如 "BAAI/bge-base-zh-v1.5"
    model_name = "paraphrase-multilingual-MiniLM-L12-v2"
    model = SentenceTransformer(model_name)

    sentence_embeddings = model.encode(
        documents,
        normalize_embeddings=True,  # L2 归一化后，点积与余弦相似度等价
        show_progress_bar=False,
    )

    print(f"\n【方法 2：Sentence-BERT（{model_name}）稠密特征】")
    print("嵌入矩阵形状：", sentence_embeddings.shape)
    for i, embedding in enumerate(sentence_embeddings):
        preview = np.round(embedding[:5], 4)
        print(f"句{i + 1}（{documents[i]}）向量前5维：{preview} ...")

    # -------------------------------
    # 对比两种特征提取方法的向量余弦相似度
    # -------------------------------
    tfidf_similarity = cosine_similarity(tfidf_matrix)
    embedding_similarity = cosine_similarity(sentence_embeddings)

    print_similarity_matrix("TF-IDF 向量余弦相似度", tfidf_similarity, documents)
    print_similarity_matrix("句嵌入向量余弦相似度", embedding_similarity, documents)


if __name__ == "__main__":
    main()
