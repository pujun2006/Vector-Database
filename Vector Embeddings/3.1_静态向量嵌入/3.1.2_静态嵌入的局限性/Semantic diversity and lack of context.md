Semantic diversity and lack of context.py代码演示了如何使用 `gensim` 训练一个极简的 **Word2Vec** 词向量模型，提取多义词 `"bank"` 的静态向量，并分别计算它与两组上下文关键词（金融语境 vs. 河岸语境）的平均余弦相似度。

---

### 分模块代码说明

#### 1. 导入依赖与准备语料

```python
from gensim.models import Word2Vec
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

sentences = [
    ["I", "went", "to", "the", "bank", "to", "deposit", "money"],
    ["The", "river", "bank", "was", "beautiful", "at", "sunset"]
]

```

* `Word2Vec` 用于训练词嵌入模型，`cosine_similarity` 用于计算两个向量之间的余弦相似度（范围通常在 `-1` 到 `1` 之间，越接近 `1` 表示方向越一致）。
* `sentences` 是已分词的二维词元列表，包含两个不同语义的 `"bank"` 用例：第一句偏金融（`deposit`、`money`），第二句偏地理景观（`river`、`beautiful`、`sunset`）。

#### 2. 训练 Word2Vec 模型并提取向量

```python
word2vec_model = Word2Vec(sentences, vector_size=50, window=3, min_count=1, workers=4)
bank_vector = word2vec_model.wv["bank"]

```

* **`vector_size=50`**：每个词映射为 50 维稠密向量。
* **`window=3`**：滑动窗口大小为 3，即预测目标词时会考虑左右各最多 3 个词的上下文。
* **`min_count=1`**：词频至少为 1 的词都保留；由于示例语料极短，设为 `1` 可避免词被过滤。
* **`workers=4`**：使用 4 个线程并行训练。
* **`word2vec_model.wv["bank"]`**：从训练好的词向量键控存储（KeyedVectors）中取出 `"bank"` 的 50 维向量。

#### 3. 获取上下文向量与计算平均相似度

```python
context1 = ["deposit", "money"]
context2 = ["river", "beautiful"]

context1_vectors = [word2vec_model.wv[word] for word in context1 if word in word2vec_model.wv]
context2_vectors = [word2vec_model.wv[word] for word in context2 if word in word2vec_model.wv]

def calculate_average_similarity(target_vector, context_vectors):
    similarities = [cosine_similarity([target_vector], [vec])[0][0] for vec in context_vectors]
    return np.mean(similarities)

```

* 列表推导式先检查词是否在 `wv` 词表中，再取出对应向量（防止 `KeyError`）。
* `cosine_similarity([target_vector], [vec])` 接收二维数组并返回 `1x1` 矩阵，因此用 `[0][0]` 提取标量相似度值，最后用 `np.mean` 求均值。

#### 4. 对比输出

```python
similarity_context1 = calculate_average_similarity(bank_vector, context1_vectors)
similarity_context2 = calculate_average_similarity(bank_vector, context2_vectors)

```

* 分别得到 `"bank"` 与 `context1`、`context2` 的平均余弦相似度，并通过 `if / else` 打印哪组上下文的平均相似度更高。

---

### 运行结果
<img width="715" height="190" alt="9b912654-dd7c-44a3-a595-159b7faf892c" src="https://github.com/user-attachments/assets/324694c6-d523-4adc-95b7-1e99595f05d0" />


---
### 分模块代码说明
这段代码通过“单向量查表”**与**“外部拼凑上下文对比”之间的反差，把静态词嵌入的局限暴露得非常清楚。


#### 代码里的具体体现

* **只取一次 `wv["bank"]`，全程不变：** 第 15 行 `bank_vector = word2vec_model.wv["bank"]` 拿到的是词表里的固定向量。后面算 `similarity_context1` 和 `similarity_context2` 时，传进去的都是同一个 `bank_vector`，没有根据“存钱”还是“河边日落”生成不同的向量。
* **多义词向量被迫“平均/折中”：** 语料里 `"bank"` 同时挨着 `deposit`/`money` 和 `river`/`beautiful`/`sunset`，训练时它的参数同时被这两类上下文拉扯，最终落在语义空间里的某个折中位置，既不是纯粹的“金融机构”，也不是纯粹的“河岸”。
* **相似度靠人工挑词平均，而非句子理解：** 代码把 `"deposit", "money"` 和 `"river", "beautiful"` 各自转成向量再求均值，这只是拿固定词向量做算术平均对比，并非模型自己读懂了整句话里 `"bank"` 的具体词义。
* **语料极小 + 缺少 `seed`，结果不稳定：** 只有 2 句话时，词频极低、共现极少，且未固定随机种子，多次运行 `similarity_context1` 与 `similarity_context2` 的大小关系甚至可能反转，说明模型并没有学到稳定的语义区分能力。

### 关键细节与潜在坑点

* **随机种子未固定**：未传入 `seed` 参数时，每次运行初始化权重和负采样结果可能不同，导致两次运行的相似度数值和比较结果发生变化。
* **语料规模极小**：只有两句话时，词共现信号非常稀疏，模型学到的向量更多反映随机初始化与局部共现，而非大规模语言统计规律。
* **静态向量的本质**：`bank_vector` 在整个脚本中是固定的单一向量，不会随句子切换而改变。
