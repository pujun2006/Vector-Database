Text Feature extraction.py代码演示了自然语言处理（NLP）中两种经典的**中文文本向量化（特征提取）方法**，并通过**余弦相似度**对比了它们在捕捉文本相似性上的差异：

1. **基于词频统计的稀疏特征（TF-IDF + 中文分词）**
2. **基于深度学习的稠密语义特征（Sentence-BERT 句嵌入）**

以下按模块对代码进行详细拆解说明：

---

## 一、 依赖库导入与环境容错

```python
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

try:
    import jieba
    HAS_JIEBA = True
except ImportError:
    HAS_JIEBA = False

```

* **`numpy`**：用于数值计算与矩阵格式化（如 `np.round`）。
* **`TfidfVectorizer`**：`scikit-learn` 中用于计算 TF-IDF（词频-逆文档频率）的工具类。
* **`cosine_similarity`**：计算向量两两之间余弦相似度的函数。
* **`SentenceTransformer`**：Hugging Face 生态下的预训练句向量模型库，用于生成高质量的文本嵌入（Embedding）。
* **`jieba` 容错机制**：英文文本天然以空格分词，而中文需要专门的分词工具。代码通过 `try...except` 检查环境是否安装了 `jieba` 分词库，并设置布尔标志 `HAS_JIEBA`，保证了代码在无 `jieba` 环境下也能降级运行而不报错。

---

## 二、 核心辅助函数

### 1. 中文分词函数：`chinese_tokenizer`

```python
def chinese_tokenizer(text: str) -> list[str]:
    if HAS_JIEBA:
        tokens = [tok.strip() for tok in jieba.lcut(text) if tok.strip()]
    else:
        tokens = [ch for ch in text if not ch.isspace()]
    return tokens

```

* **作用**：将连续的中文句子切分为词语（Token）列表，供后续的 `TfidfVectorizer` 使用。
* **逻辑**：
* 若安装了 `jieba`，调用 `jieba.lcut(text)` 进行精确模式分词，并过滤掉空白字符（例如 `"猫喜欢晒太阳"` -> `['猫', '喜欢', '晒太阳']`）。
* 若未安装 `jieba`，回退为**按单字切分**（Character-level tokenization），即把每个非空汉字当作独立特征。



### 2. 相似度矩阵格式化输出：`print_similarity_matrix`

```python
def print_similarity_matrix(title: str, matrix: np.ndarray, labels: list[str]) -> None:

```

* **作用**：将二维的 `4×4` 相似度数值矩阵对齐打印成易读的表格形式，方便直观对比 4 个句子两两之间的相似程度（取值范围通常在 `0` 到 `1` 之间，越接近 `1` 表示越相似）。

---

## 三、 主流程 `main()` 详解

代码准备了 4 条简短的中文测试语料（`documents`）：

* **句1**：`"猫喜欢晒太阳"`
* **句2**：`"狗是人类最好的朋友"`
* **句3**：`"猫和狗是常见的宠物"`
* **句4**：`"宠物给人带来快乐"`

### 方法 1：TF-IDF 稀疏词法特征提取

```python
tfidf_vectorizer = TfidfVectorizer(
    tokenizer=chinese_tokenizer,
    token_pattern=None,  # 自定义 tokenizer 时需显式关闭默认正则分词
    lowercase=False,
)
tfidf_matrix = tfidf_vectorizer.fit_transform(documents)

```

* **参数细节**：
* `tokenizer=chinese_tokenizer`：接管默认分词器，使用自定义的中文分词函数。
* `token_pattern=None`：当传入自定义 `tokenizer` 时，`scikit-learn` 要求将其设为 `None`，否则会触发警告并忽略默认正则。
* `lowercase=False`：中文不存在大小写转换，关闭此项可略微提升处理效率并保留原始大小写英文字母。


* **核心原理**：
* **TF（词频）**：词在当前句子中出现的频率越高，权重越大。
* **IDF（逆文档频率）**：词在所有句子中越罕见，区分度越高，权重越大。


* **输出特征**：
* `tfidf_matrix` 是一个**稀疏矩阵（Sparse Matrix）**，维度为 `(4, V)`，其中 `4` 是句子数量，`V` 是语料库去重后的总词表大小（约十几个词）。矩阵中大部分元素为 `0`。



### 方法 2：Sentence-BERT 稠密语义特征提取

```python
model_name = "paraphrase-multilingual-MiniLM-L12-v2"
model = SentenceTransformer(model_name)

sentence_embeddings = model.encode(
    documents,
    normalize_embeddings=True,
    show_progress_bar=False,
)

```

* **模型选择**：`paraphrase-multilingual-MiniLM-L12-v2` 是一个支持包括中文在内的 50 多种语言的轻量级多语言预训练模型。注释中也提示了中文场景下更常用的专用模型 `BAAI/bge-base-zh-v1.5`。
* **核心原理**：基于 Transformer 架构，将整句话映射到固定长度的连续向量空间中，能够捕捉词语背后的**深层语义**（例如理解“猫”、“狗”都属于“宠物”）。
* **关键参数与输出**：
* `normalize_embeddings=True`：对输出的向量做 **L2 归一化**（使每个向量的模长为 1）。归一化后，两个向量的**点积（Dot Product）直接等于余弦相似度**，能大幅加速后续大规模检索计算。
* `sentence_embeddings` 是一个**稠密矩阵（Dense Matrix）**，形状为 `(4, 384)`（该模型固定输出 384 维浮点数向量），每个维度都包含非零语义信息。



### 方法对比：余弦相似度计算

```python
tfidf_similarity = cosine_similarity(tfidf_matrix)
embedding_similarity = cosine_similarity(sentence_embeddings)

```

通过计算两者的余弦相似度矩阵，可以清晰看到两种方法的本质区别：

| 对比维度 | 方法 1：TF-IDF（词法匹配） | 方法 2：Sentence-BERT（语义匹配） |
| --- | --- | --- |
| **矩阵形态** | 稀疏矩阵 `(4, 词表大小)`，维度随词量增长 | 稠密矩阵 `(4, 384)`，固定低维向量 |
| **匹配机制** | **严格字面重叠**（Exact Match） | **上下文语义理解**（Semantic Match） |
| **典型表现** | **句1**（猫...）和 **句2**（狗...）没有共同词汇，相似度为 **`0.0000`** | 模型知道“猫”和“狗”都是动物/宠物，**句1** 和 **句2** 仍具有较高的语义相似度（通常在 `0.3~0.5` 左右） |
| **适用场景** | 关键词精确搜索、专有名词匹配、计算资源受限场景 | 语义检索（RAG）、智能问答、同义句识别、文本聚类 |

---
### 运行结果
<img width="1190" height="311" alt="58e969ad-26ca-41bf-8957-692c68ee34e1" src="https://github.com/user-attachments/assets/2d23bbcb-8ebe-4d9d-bb30-04c00703ec79" />
<img width="839" height="591" alt="c001cac8-b4ae-4483-87dd-5842b19a1e5b" src="https://github.com/user-attachments/assets/ace3849f-f084-4d47-b485-a31bff744c43" />

