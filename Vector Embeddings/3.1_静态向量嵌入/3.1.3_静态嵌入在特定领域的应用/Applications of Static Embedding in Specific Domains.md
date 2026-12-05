Applications of Static Embedding in Specific Domains.py代码演示了如何用 `gensim` 的 `Word2Vec` 完成**通用语料预训练 $\rightarrow$ 领域语料增量继续训练（Continue Training） $\rightarrow$ OOV 安全查询与近邻检索 $\rightarrow$ 下游分类任务评测 $\rightarrow$ 归一化向量矩阵导出**的完整流程。

---

## 分模块详细说明

### 1. 随机种子与语料准备（第 1～2 步）

* **`SEED = 42` 与 `np.random.seed(SEED)`：** 固定 NumPy 随机状态，并配合 `Word2Vec(..., seed=SEED)` 降低不同运行间初始化与采样波动带来的结果差异。
* **`general_corpus` 与 `medical_corpus`：** 分别构造日常通用语料与医学影像/心电检查语料（分词后的二维词元列表 `list[list[str]]`），并通过列表乘法扩充样本重复次数，使小样本演示也能发生足够次数的词窗口共现更新。

### 2. 通用模型与领域增量模型训练（第 3～4 步）

* **`base_model`：** 直接在 `general_corpus` 上训练 100 维 Skip-gram（`sg=1`）模型，窗口大小 `window=5`，`min_count=1`，迭代 `epochs=20`。Skip-gram 对低频词和局部共现关系通常比 CBOW 更敏感。
* **`domain_model`（领域继续训练）：**
1. 先用 `build_vocab(general_corpus)` 与 `train(general_corpus, total_examples=domain_model.corpus_count, epochs=15)` 建立基础语义空间。
2. 再调用 `build_vocab(medical_corpus, update=True)` 将医疗领域新词并入词表，并调用 `train(medical_corpus, total_examples=domain_model.corpus_count, epochs=25)` 继续更新权重。


* **注意：** 增量训练时 `total_examples` 应与当前 `train` 传入语料的样本规模对齐（此处代码直接复用了 `domain_model.corpus_count`；在更严谨的工程脚本中，建议显式传入 `len(medical_corpus)` 以避免学习率衰减调度器按旧语料规模计算步数）。



### 3. 安全查询封装与词级评估（第 1、2 段输出逻辑）

* **`safe_similarity(model, word_a, word_b)`：** 在调用 `cosine_similarity` 前检查 `word_a`、`word_b` 是否均在 `model.wv` 中，避免未登录词直接抛出 `KeyError`；并用 `.reshape(1, -1)` 将单条向量转为二维矩阵输入。
* **`safe_most_similar(model, word, topn)`：** 封装 `model.wv.most_similar(...)`，在词不在词表时返回空列表 `[]`，便于线上或批处理脚本做兜底。
* **词级对比：** 对比 `("CT", "MRI")`、`("MRI", "扫描")`、`("心电图", "心脏")` 在通用模型与领域模型中的表现，并列出领域模型中与目标词余弦相似度最高的 `topn` 近邻词。

### 4. 下游分类任务评测（第 5 步）

* **`sentence_embedding(model, tokens, dim)`：** 将句子中已登录词的静态向量取算术平均（Mean Pooling），得到固定维度的句向量；若整句词元均不在词表中，则返回全零向量 `np.zeros(dim, dtype=np.float32)`。
* **分类器对比：** 用相同的 `train_data` 与 `test_data`（区分“医学检查/影像诊断” `1` 与“日常生活/非医疗” `0`）分别提取 `base_model` 和 `domain_model` 的句向量特征，训练 `LogisticRegression` 并在测试集上对比 `accuracy_score`。

### 5. 归一化向量导出（第 6 步）

* **`domain_model.wv.fill_norms(force=True)`：** 强制重新计算词向量的 L2 范数缓存，确保增量训练后范数是最新的。
* **`domain_model.wv.get_normed_vectors()`：** 返回单位长度归一化后的二维矩阵 `(vocab_size, vector_size)`。向量归一化后，**内积（Inner Product）即等价于余弦相似度**，可直接导入 FAISS `IndexFlatIP` 等检索索引或保存为 `.npy` 文件供下游服务加载。

---

## 运行结果
<img width="1126" height="405" alt="c7eb7de6-aa0e-401f-89fe-749bbc6739a5" src="https://github.com/user-attachments/assets/2a20f490-b878-4471-9c5a-a608feedcbb2" />

---
## 潜在细节与工程注意事项

1. **增量训练 `total_examples` 参数：** 第二次 `domain_model.train(...)` 传入的是 `medical_corpus`，显式写 `total_examples=len(medical_corpus)` 比直接写 `domain_model.corpus_count` 更不容易在语料长度变化时误导学习率衰减。
2. **句向量平均的局限：** 简单求平均会弱化词序和核心词权重；在真实文本分类或检索中，常结合 TF-IDF 加权平均，或仅将其作为轻量特征/召回器，再由更强的模型做精排。
3. **维度一致性：** `sentence_embedding(..., dim=100)` 中的 `dim` 建议直接取 `model.vector_size`，避免修改 `vector_size` 后忘记同步修改函数默认参数。
