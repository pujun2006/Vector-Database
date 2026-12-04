Word2Vec.py代码是一个完整的 **词向量（Word Embedding）入门与实践示例**，主要使用 `gensim`、`numpy` 和 `scikit-learn` 演示两件事：

1. **从零训练 Word2Vec**：用一段极小的中文语料训练词向量，查看向量维度、余弦相似度和近义词。
2. **加载与测试 GloVe 向量**：支持读取本地文本格式词向量、通过 `gensim.downloader` 自动下载官方预训练模型，或在离线/无文件时自动生成模拟数据跑通流程，并演示余弦相似度与经典词类比（`king - man + woman`）。

---

### 核心架构与模块拆解

| 函数 / 模块 | 核心职责 | 关键细节 |
| --- | --- | --- |
| `train_word2vec_demo` | 基于中文分词列表训练 `Word2Vec` | 支持 `sg=1`（Skip-gram）与 `sg=0`（CBOW），使用负采样（`negative=5`） |
| `generate_mock_glove` | 生成模拟 GloVe 文本文件 | 按语义簇构造向量，并显式注入 `king - man + woman ≈ queen` 的线性关系 |
| `load_glove_kv` | 兼容加载无表头的词向量文件 | 优先用 `gensim` 4.x 的 `no_header=True`；若遇旧版本 `TypeError`，自动补写临时表头再加载 |
| `load_or_prepare_glove` | 统一获取 GloVe `KeyedVectors` | 按「本地文件 → 自动下载 → 模拟生成 → 返回 `None`」顺序兜底 |
| `compare_glove_embeddings` | 评估向量空间性质 | 对比 `gensim` 与 `sklearn` 的余弦相似度，并执行向量加减词类比 |

---

### 逐段深度解析

#### 1. `train_word2vec_demo(sg: int = 1)`：小语料训练 Word2Vec

* **输入语料**：`sentences` 是已经分好词的二维列表（中文未做真实分词，而是按词/字粒度拆分）。由于语料只有 4 句话、词表很小，设置 `min_count=1` 保留所有词；实际工程中通常设 `min_count=5` 或更高以过滤低频噪声。
* **关键超参数**：
* `vector_size=50`：每个词映射为 50 维稠密向量。
* `window=3`：上下文滑动窗口半径为 3。
* `sg=1`：Skip-gram（用中心词预测周围词），通常对生僻词、小语料表现更好；`sg=0` 为 CBOW（用周围词预测中心词），训练更快。
* `negative=5`：负采样个数，用于加速训练并拉开非上下文词的距离。
* `seed=42`：固定随机种子，便于复现（注意多线程 `workers>1` 在部分环境下仍可能存在微小浮点差异）。


* **结果输出**：通过 `model.wv`（`KeyedVectors`）查询 `"猫"` 的向量切片、`similarity()` 余弦相似度以及 `most_similar()` 最相似词。

#### 2. `generate_mock_glove(...)`：构造可验证的模拟 GloVe 数据

* 真实的 GloVe 预训练文件（如 `glove.6B.50d.txt`）体积较大且**没有第一行的“词数 维度”表头**，每行格式为 `word v1 v2 ... v50`。
* 该函数先为所有词生成基础高斯噪声，再对 `animal`、`royalty_m`、`royalty_f`、`tech` 四个语义簇叠加簇中心向量，最后通过：
```python
vectors["queen"] = vectors["king"] - vectors["man"] + vectors["woman"] + ...

```


人为构造出词向量空间中的类比结构，方便在没有网络或大模型文件时验证下游评估逻辑。

#### 3. `load_glove_kv` 与 `load_or_prepare_glove`：兼容加载与兜底策略

* `load_glove_kv` 处理了 `gensim` 版本差异：`gensim 4.x` 的 `KeyedVectors.load_word2vec_format` 支持 `no_header=True` 直接读取无表头 GloVe 文件；旧版本（如 `3.x`）会抛出 `TypeError`，于是代码自动生成带 `<vocab_size> <dim>` 表头的 `.w2v.tmp` 临时文件加载，并在 `finally` 块中清理临时文件。
* `load_or_prepare_glove` 体现了典型的**工程容错/降级设计**：
1. 优先读 `glove_path`；
2. 若不存在且 `auto_download=True`，调用 `api.load("glove-wiki-gigaword-50")` 下载并导出为无表头文本（`write_header=False`）；
3. 若下载失败或未开启下载，且 `fallback_to_mock=True`，则生成模拟文件保证主流程可运行。



#### 4. `compare_glove_embeddings`：相似度与词类比验证

* **相似度双实现对比**：`glove_kv.similarity("cat", "dog")` 与 `sklearn.metrics.pairwise.cosine_similarity` 计算的是同一指标（向量点积除以模长乘积，范围通常在 `[-1, 1]`）。
* **词类比**：`most_similar(positive=["king", "woman"], negative=["man"], topn=3)` 在向量空间中寻找与 $\vec{v}_{\text{king}} - \vec{v}_{\text{man}} + \vec{v}_{\text{woman}}$ 余弦相似度最高的词（通常会把输入词本身排除或排在对应位置，返回最匹配的候选词列表）。

---

### 运行结果
<img width="1329" height="334" alt="be128fb8-89f7-4d1f-9997-495744b166fe" src="https://github.com/user-attachments/assets/bdaae3c3-139b-4e1b-bbaf-7186c19cdf56" />

---
### 实际运行时的潜在注意点

* **语料规模与效果预期**：`train_word2vec_demo` 语料极少，相似度与近义词结果仅用于演示 API 用法，不代表真实语义质量。
* **模拟数据的局限**：`generate_mock_glove` 显式写死了 `king - man + woman` 关系，适合跑通代码与单元测试，但不能用来衡量真实语料上的泛化能力。
* **文件副作用**：默认参数下运行会在当前工作目录生成 `glove.6B.50d.txt`（模拟文件）；如果之后想换成真实的 `glove.6B.50d.txt`，需先替换或删除该模拟文件。
