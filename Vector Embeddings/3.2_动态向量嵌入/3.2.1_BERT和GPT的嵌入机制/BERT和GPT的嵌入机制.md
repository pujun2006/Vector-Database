**BERT** 和 **GPT** 的嵌入机制都建立在 **Transformer** 架构之上：先将离散的 Token 映射为稠密向量，再注入位置信息，最后经多层自注意力（Self-Attention）演变为**动态上下文嵌入（Contextualized Embeddings）**。两者的核心差异不在于词元查找表本身，而在于**输入嵌入的组成维度**（BERT 多出句段嵌入 `Segment Embedding`）以及**上下文融合时的注意力掩码机制**（BERT 双向无掩码 vs. GPT 单向因果掩码）。
<img width="970" height="471" alt="ee95bbd6-7124-450d-b24a-e5392b5df81e" src="https://github.com/user-attachments/assets/2cc4906b-ec63-4a81-a598-1c0f89daac6e" />

---

## 一、 输入层静态嵌入的构成

在进入 Transformer 堆叠层之前，模型会为序列中第 $t$ 个 Token 构造初始输入向量 $E_t \in \mathbb{R}^d$（其中 $d$ 为隐藏层维度，如 `bert-base` 中 $d = 768$）：

### 1. Token Embedding（词元嵌入）

* **分词与词表查表**：文本先经过子词分词（BERT 常用 **WordPiece**，GPT 早期用 **BPE**，现代 GPT 多用 **Byte-level BPE**）转换为整数 ID，再通过可学习矩阵 $W_{\text{tok}} \in \mathbb{R}^{\vert{}V\vert{} \times d}$ 查表得到基础语义向量。
* **特殊标记**：
* **BERT**：引入 `[CLS]`（序列聚合表征，常用于分类任务）、`[SEP]`（句子边界分隔符）以及 `[MASK]`（MLM 预训练遮挡标记）。
* **GPT**：早期 GPT-1 使用 `<bos>`、`<eos>` 等控制符；现代自回归 GPT 侧重因果续写，通常不依赖 `[MASK]`。



### 2. Position Embedding（位置嵌入）

自注意力机制本身对词序排列不变，必须显式编码位置信息：

* **BERT 与 GPT-1/2/3（可学习绝对位置嵌入）**：维护位置查找表 $W_{\text{pos}} \in \mathbb{R}^{L_{\max} \times d}$，为位置 $0, 1, \dots, L-1$ 分配独立向量，与词元嵌入逐元素相加。缺点是受限于最大序列长度 $L_{\max}$。
* **现代 GPT 演进**：为提升长上下文外推与相对位置建模能力，现代大模型常将绝对位置查表替换为 **RoPE**（Rotary Position Embedding，旋转位置编码）或 **ALiBi** 等机制，将位置信息融入注意力计算过程。

### 3. Segment / Token Type Embedding（句段嵌入，BERT 特有）

* **BERT**：由于预训练包含 **NSP**（Next Sentence Prediction，下一句预测）或句对匹配任务，BERT 额外引入句段查表 $W_{\text{seg}} \in \mathbb{R}^{2 \times d}$ 区分“句子 A（0）”与“句子 B（1）”，初始向量为三者相加：

$$E_t = E_{\text{tok}}(x_t) + E_{\text{pos}}(t) + E_{\text{seg}}(s_t)$$


* **GPT**：自回归语言建模直接将整段文本拼接为单一 Token 流，**不使用**独立的 Segment Embedding，初始输入通常为：

$$E_t = E_{\text{tok}}(x_t) + E_{\text{pos}}(t)$$



（随后通常接 LayerNorm 与 Dropout 稳定训练）。

---

## 二、 上下文动态嵌入的演进机制

初始嵌入 $E_t$ 只是静态起点；真正赋予 BERT 和 GPT 强大表征能力的是经过 $L$ 层 Transformer Block 后的**深层上下文向量** $H^{(L)}_t$。同一词元在不同语境下会获得不同的向量表示。
<img width="1190" height="636" alt="64a6611a-87c1-485c-8d28-cd34cea44a2c" src="https://github.com/user-attachments/assets/1dc6870d-aa00-4350-97d8-e42fd900ab43" />

### 1. BERT：双向自注意力嵌入（Encoder-only）

* **注意力视野**：BERT 使用标准的**无掩码多头自注意力**，第 $t$ 个 Token 的 Query 可以同时关注**左侧与右侧**的所有 Token（Padding 位置除外）。
* **训练目标驱动表征**：通过 **MLM**（Masked Language Modeling，随机遮挡约 15% 的 Token 并预测原词），迫使模型综合上下文双侧线索推断被遮挡词，因此输出向量天然适合**双向上下文理解、语义检索与抽取式任务**。

### 2. GPT：因果单向自注意力嵌入（Decoder-only）

* **注意力视野**：GPT 使用 **Masked Multi-Head Self-Attention**，通过上三角因果掩码（Causal Mask，将未来位置注意力得分置为 $-\infty$）限制第 $t$ 个 Token 只能关注位置 $\le t$ 的历史 Token。
* **训练目标驱动表征**：通过 **CLM**（Causal Language Modeling，从左到右逐词预测下一个 Token），第 $t$ 步的隐藏状态仅聚合了前 $t$ 个词的信息，天然契合**自回归生成**与推理时的 **KV Cache** 增量缓存复用。

---

## 三、 BERT 与 GPT 嵌入机制核心对比

| 维度 | BERT | GPT（经典及现代演进） |
| --- | --- | --- |
| **架构定位** | Encoder-only（编码器） | Decoder-only（解码器） |
| **输入嵌入组成** | `Token + Position + Segment` 三向量相加 | 经典为 `Token + Position` 相加；现代常改用 RoPE 等位置机制 |
| **分词器常见方案** | WordPiece | BPE / Byte-level BPE |
| **上下文依赖方向** | **双向**（同时看左右上下文） | **单向因果**（仅看当前及左侧历史） |
| **表征提取方式** | 任意 Token 层向量、池化后的 `[CLS]` 或 Mean Pooling | 序列末尾 Token 隐藏状态或逐步生成的 Token 表征 |
| **典型适用场景** | 语义向量检索、文本分类、NER、句对匹配 | 文本生成、对话、代码编写、逻辑推理与指令遵循 |

---

## 四、 工程实践中的关键细节

1. **向量检索与语义相似度**：直接使用 BERT 的原始 `[CLS]` 向量往往效果有限，实际做 Dense Retrieval 时常采用 Mean Pooling 或专门微调的句子嵌入模型；而用 Decoder LLM 做 Embedding 时，通常取最后一个非 Padding Token 的隐藏状态作为整段文本的汇总表征。
2. **输入长度与 Padding**：批处理时短序列会补 `[PAD]` 或填充 Token，注意在计算注意力权重时需通过 `attention_mask` 屏蔽填充位置，避免无效噪声污染有效 Token 的嵌入向量。

如果你想进一步深入，我们可以针对你的具体应用场景展开：

1. 结合你本地的 RAG 或向量检索实验，对比不同池化方式与嵌入模型对召回效果的影响。
2. 推导 **RoPE**（旋转位置编码）的复数/二维旋转矩阵公式，看它是如何替代传统绝对位置嵌入的。
