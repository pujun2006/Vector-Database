Embeddings in BERT and GPT.py代码围绕**双模型加载、词元下标安全定位、推理模式控制、动态向量提取与相似度对比**五个核心环节展开。下面逐段拆解其设计意图与运行细节。

---

## 一、 模型与分词器加载阶段

```python
bert_name = "bert-base-uncased"
gpt_name = "gpt2"

bert_tokenizer = AutoTokenizer.from_pretrained(bert_name)
bert_model = BertModel.from_pretrained(bert_name).eval()

gpt_tokenizer = AutoTokenizer.from_pretrained(gpt_name)
gpt_model = GPT2Model.from_pretrained(gpt_name).eval()

```

* **`AutoTokenizer` 统一接口**：分别加载 `bert-base-uncased` 与 `gpt2` 对应的分词器，自动处理各自的词表映射、大小写规则（BERT uncased 会转小写）及子词切分策略。
* **基座模型而非任务头**：选用 `BertModel` 与 `GPT2Model`（而非带 MLM/LM 预测头的 `ForMaskedLM` 或 `ForCausalLM`），直接获取深层隐藏状态，避免任务输出头投影干扰通用表征分析。
* **`.eval()` 切换推理模式**：关闭模型内部的 `Dropout` 随机失活层，保证多次运行同一输入时得到的向量完全确定、可复现。

---

## 二、 目标词下标定位：`find_target_token_index`

```python
def find_target_token_index(sentence: str, target_word: str, tokenizer) -> int:
    encoded = tokenizer(sentence, return_tensors="pt")
    input_ids = encoded["input_ids"][0]

    candidates = []
    for variant in (f" {target_word}", target_word):
        token_ids = tokenizer.encode(variant, add_special_tokens=False)
        if token_ids:
            first_id = token_ids[0]
            matches = (input_ids == first_id).nonzero(as_tuple=True)[0]
            if len(matches) > 0:
                candidates.append(int(matches[0].item()))

    if not candidates:
        raise ValueError(f"在句子中未找到词 '{target_word}' 的对应 token: {sentence}")

    return candidates[0]

```

### 为什么这样写？

1. **兼容 BPE 空格前缀与无空格分词**：在 GPT-2 等 Byte-level BPE 分词器中，句中词通常以 `" bank"`（带前导空格）编码，而句首词或 BERT 词表则常以 `"bank"` 编码。依次尝试 `f" {target_word}"` 和 `target_word`，能提高跨模型匹配准确率。
2. **`add_special_tokens=False`**：只编码目标词本身，防止在前缀探测时混入 `[CLS]`、BOS 等特殊符号 ID。
3. **子词首 Token 对齐**：若目标词被拆分为多个 subword，取 `token_ids[0]` 在整句 `input_ids` 中的首个匹配下标 `matches[0]`，作为该词在序列中的起始位置。
4. **显式异常兜底**：未匹配到任何位置时直接抛出 `ValueError`，避免原代码 `[0][0]` 空张量索引越界或静默错位。

---

## 三、 动态上下文向量提取：`get_contextual_word_embedding`

```python
def get_contextual_word_embedding(sentence: str, target_word: str, tokenizer, model):
    inputs = tokenizer(sentence, return_tensors="pt", truncation=True, max_length=128)
    idx = find_target_token_index(sentence, target_word, tokenizer)

    with torch.no_grad():
        outputs = model(**inputs)
        vec = outputs.last_hidden_state[0, idx, :].cpu().numpy()

    return vec

```

* **`with torch.no_grad():`**：禁用自动求导图构建，降低显存/内存开销并加快前向推理速度。
* **`outputs.last_hidden_state` 维度解析**：返回形状为 `[batch_size, seq_len, hidden_size]`（如 `bert-base` 为 `[1, seq_len, 768]`）。通过 `[0, idx, :]` 取出第 0 条样本、第 `idx` 个 token 的完整隐藏向量，再经 `.cpu().numpy()` 转为一维 NumPy 数组供后续计算。

---

## 四、 相似度计算与结果对比

```python
bert_vec1 = get_contextual_word_embedding(sentence1, "bank", bert_tokenizer, bert_model)
bert_vec2 = get_contextual_word_embedding(sentence2, "bank", bert_tokenizer, bert_model)
bert_sim = cosine_similarity([bert_vec1], [bert_vec2])[0][0]

```

* **余弦相似度衡量方向一致性**：`cosine_similarity` 计算两个向量夹角余弦值（范围 `[-1, 1]`，越接近 `1` 表示语义/表征方向越相近）。
* **双模型对照观察点**：
* `bert_sim` 反映 BERT 在**双向上下文**融合后，同一词元在“金融机构”与“河岸”语境下的向量偏移程度；
* `gpt_sim` 反映 GPT-2 在**单向因果注意力**下，仅依赖左侧历史上下文时同一词元的向量差异。

<img width="828" height="196" alt="cbbbb1ba-6203-4fe3-a69c-01ade643e042" src="https://github.com/user-attachments/assets/71a68da8-ce5a-4f29-8bc0-22d3c0973907" />


---

## 五、 可进一步扩展的工程细节

* **多子词聚合**：若某词被拆成 `["bank", "##ing"]` 或多个 subword，取首个 subword 只是近似；更精细的做法是根据 `tokenizer` 的 `word_ids()`（或 offset mapping）找到属于同一词的全部 token 下标，再做均值池化。
* **句级表征与检索场景**：单词向量适合观察词义消歧与注意力视野；若用于语义检索或文本聚类，通常需对整句有效 token 做 **Mean Pooling**（配合 `attention_mask` 排除 padding），或改用专门针对句向量优化的 Embedding 模型。
