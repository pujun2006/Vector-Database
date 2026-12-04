Text Embedding.py代码实现了一个**基于 Sentence-BERT 的中文文本语义嵌入与相似度检索示例**：将 4 条围绕“数据库、嵌入向量与人工智能”的中文句子编码为归一化稠密向量，计算两两余弦相似度矩阵，并找出与指定文档最相似的候选文本。

---

## 一、 依赖库与语料准备

```python
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

documents = [
    "向量数据库用于高维向量检索",
    "传统数据库主要用于结构化数据管理",
    "嵌入向量捕捉文本语义信息",
    "人工智能推动了向量数据库的发展",
]

```

* **`SentenceTransformer`**：加载预训练句向量模型，直接输出句子级稠密嵌入，无需像传统词袋/TF-IDF 那样单独编写中文分词逻辑。
* **`cosine_similarity`**：接收二维特征矩阵，计算任意两行向量之间的余弦相似度，返回形状为 `(N, N)` 的对称矩阵（本例中为 `(4, 4)`）。
* **`numpy`**：用于查看矩阵维度（`.shape`）、四舍五入格式化输出（`np.round`）以及按相似度排序检索索引（`np.argsort`）。
* **`documents`**：包含 4 条中文短句，其中第 1 句与第 4 句均涉及“向量数据库”，第 3 句涉及“嵌入向量”，第 2 句聚焦“传统数据库”，便于观察语义远近。

---

## 二、 模型加载与归一化句向量生成

```python
model_name = "paraphrase-multilingual-MiniLM-L12-v2"
model = SentenceTransformer(model_name)

embeddings = model.encode(
    documents,
    normalize_embeddings=True,
    show_progress_bar=False,
)

```

* **`model_name = "paraphrase-multilingual-MiniLM-L12-v2"`**：选用多语言句向量模型，对中文语义的对齐与区分能力优于纯英文 MiniLM；注释中也提示可切换为 `BAAI/bge-base-zh-v1.5` 等中文专用嵌入模型。
* **`normalize_embeddings=True`**：对每条句向量做 L2 归一化（向量模长为 `1`）。归一化后，向量内积与余弦相似度在数学上等价，更贴近向量数据库与检索系统的常见工程设置。
* **`show_progress_bar=False`**：关闭编码时的终端进度条，使日志输出保持简洁。
* **输出形态**：`embeddings` 是形状为 `(4, 384)` 的二维浮点数组（4 条文档 × 384 维语义向量）。

---

## 三、 向量预览、相似度矩阵与最近邻检索

```python
print(f"使用模型：{model_name}")
print(f"嵌入矩阵形状：{embeddings.shape}\n")
print("生成的嵌入向量：")
for i, embedding in enumerate(embeddings):
    print(f"文档{i + 1}的向量：{np.round(embedding[:5], 4)} ...")

similarity_matrix = cosine_similarity(embeddings)

print("\n嵌入向量之间的余弦相似度矩阵：")
print(np.round(similarity_matrix, 4))

query_index = 0
similarities = similarity_matrix[query_index]
most_similar_index = np.argsort(similarities)[-2]
print(
    f"\n与文档{query_index + 1}（“{documents[query_index]}”）最相似的文档是"
    f"文档{most_similar_index + 1}（“{documents[most_similar_index]}”），"
    f"相似度为：{similarities[most_similar_index]:.4f}"
)

```

* **向量预览（`embedding[:5]`）**：单条向量有 384 维，只打印前 5 维并保留 4 位小数，用于快速确认数值已生成且非全零。
* **相似度矩阵（`similarity_matrix`）**：对角线元素（`i == j`）为文档与自身的相似度（约 `1.0000`）；非对角线元素反映不同文档之间的语义接近程度，值越高表示语义越相关。
* **最近邻检索逻辑**：
1. 令 `query_index = 0`，取出第 1 条文档（`"向量数据库用于高维向量检索"`）与其他所有文档的相似度数组 `similarities`。
2. `np.argsort(similarities)` 默认按**升序**返回下标排序：最大值（通常是文档 1 自身）排在最后一位 `[-1]`，**次大值**排在倒数第二位 `[-2]`，即除自身外最相似的文档索引。
3. 最后格式化输出最相似文档的编号、原文内容及相似度得分。
---
## 四、 运行结果
<img width="999" height="430" alt="a242e877-8ede-446d-a49a-04c4921b081e" src="https://github.com/user-attachments/assets/7c0eabf7-1c40-40af-85d2-e93240578f8d" />
