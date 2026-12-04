from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# 示例文本数据
documents = [
    "向量数据库用于高维向量检索",
    "传统数据库主要用于结构化数据管理",
    "嵌入向量捕捉文本语义信息",
    "人工智能推动了向量数据库的发展",
]

# 1. 替换为中文效果更好的多语言/中文嵌入模型
# 也可按需切换为中文专用模型，例如 "BAAI/bge-base-zh-v1.5"
model_name = "paraphrase-multilingual-MiniLM-L12-v2"
model = SentenceTransformer(model_name)

# 2. 开启 L2 归一化，使向量模长为 1，点积与余弦相似度等价
embeddings = model.encode(
    documents,
    normalize_embeddings=True,
    show_progress_bar=False,
)

# 打印生成的嵌入向量
print(f"使用模型：{model_name}")
print(f"嵌入矩阵形状：{embeddings.shape}\n")
print("生成的嵌入向量：")
for i, embedding in enumerate(embeddings):
    print(f"文档{i + 1}的向量：{np.round(embedding[:5], 4)} ...")

# 计算嵌入向量之间的余弦相似度
similarity_matrix = cosine_similarity(embeddings)

# 打印相似度矩阵
print("\n嵌入向量之间的余弦相似度矩阵：")
print(np.round(similarity_matrix, 4))

# 示例：查找与某文档最相似的文档
query_index = 0  # 查询第一个文档
similarities = similarity_matrix[query_index]
# 按相似度升序排列后，[-1] 为自身，[-2] 为除自身外最相似的文档
most_similar_index = np.argsort(similarities)[-2]
print(
    f"\n与文档{query_index + 1}（“{documents[query_index]}”）最相似的文档是"
    f"文档{most_similar_index + 1}（“{documents[most_similar_index]}”），"
    f"相似度为：{similarities[most_similar_index]:.4f}"
)
