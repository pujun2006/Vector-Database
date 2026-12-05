Dynamically generate different word vectors based on context.py代码演示了如何使用 **`bert-base-chinese`** 提取同一个汉字（“月”）在不同语境下的**上下文词向量（Contextualized Word Embeddings）**，并通过**余弦相似度**衡量它们在语义空间中的接近程度。

与传统静态词向量（如 Word2Vec）不同，BERT 中的“月”在每句话里都会融合前后文信息，因此得到的向量是动态变化的。

---

### 一、 核心原理与整体流程

1. **分词与编码**：将中文句子切分为字级 Token，映射为词表 ID，并加上 `[CLS]`（句首）和 `[SEP]`（句尾）特殊标记。
2. **前向传播（无梯度）**：在 `torch.no_grad()` 与 `.eval()` 模式下运行 BERT，获取最后一层隐藏状态 `last_hidden_state`，其形状为 `[batch_size, seq_len, hidden_size]`（`bert-base-chinese` 的 `hidden_size` 为 `768`）。
3. **定位与提取**：找到目标字 `"月"` 对应的 `token_index`，取出该位置的 `768` 维向量并转为 NumPy 数组。
4. **相似度对比**：使用余弦相似度（Cosine Similarity，取值范围 `[-1, 1]`，越接近 `1` 表示向量方向越一致）比较不同语境下“月”的向量差异。

---

### 二、 分步代码解析

#### 1. 环境与模型初始化

```python
hf_logging.set_verbosity_error()
model_name = "bert-base-chinese"
tokenizer = BertTokenizer.from_pretrained(model_name)
model = BertModel.from_pretrained(model_name).eval()

```

* `hf_logging.set_verbosity_error()`：屏蔽 Hugging Face 加载权重时的冗余提示，只保留错误信息。
* `.eval()`：将模型切换到**评估模式**，关闭 Dropout 等仅在训练阶段生效的操作，保证每次推理结果确定、稳定。

#### 2. 语料准备

`s1`、`s2`、`s3` 均选自朱自清《荷塘月色》，虽然都包含“月”字，但搭配与意境不同（“月光”泻叶、“月色”朦胧、“满月”轻云）。这正是观察**上下文表征差异**的典型素材。

#### 3. 核心函数 `get_char_embedding`

```python
def get_char_embedding(sentence: str, target_char: str, tokenizer, model) -> np.ndarray:

```

该函数做了四层防御性检查与提取：

* **单字校验**：`len(target_char) != 1`。`bert-base-chinese` 以单字为主要 Token 粒度，传入多字或空字符串会直接报错。
* **词表与 `[UNK]` 检查**：通过 `convert_tokens_to_ids` 查询 ID；若等于 `unk_token_id`，说明字符不在词表中，避免静默退化为未知符向量。
* **句中定位**：`matches = (input_ids == target_id).nonzero(as_tuple=True)[0]` 找出所有匹配位置；若为 `0`，说明句子里没有这个字。当前实现取第一个匹配位置 `matches[0]`。
* **提取最后一层向量**：
```python
with torch.no_grad():
    outputs = model(**inputs)
    vec = outputs.last_hidden_state[0, token_index, :].cpu().numpy()

```


`torch.no_grad()` 省去反向传播所需的计算图与显存开销；`[0, token_index, :]` 表示第 `0` 条样本、第 `token_index` 个 Token 的全部 `768` 维特征。

#### 4. 相似度计算与结果打印

```python
sim_1_2 = cosine_similarity([vec_s1], [vec_s2])[0][0]

```

* `cosine_similarity` 接收二维数组（此处为 `[1, 768]`），返回 `[1, 1]` 的相似度矩阵，用 `[0][0]` 取出标量浮点数。
* 最后打印三组相似度（保留 4 位小数）以及三个向量各自的前 5 维数值，用于直观观察差异。

---

### 三、 运行结果
<img width="695" height="200" alt="0e9c984e-ff6b-4722-b1ea-2c3cb12d23fe" src="https://github.com/user-attachments/assets/231fd224-f4cf-4f90-bc98-0c9872c8eaa4" />

---
### 四、 潜在细节与改进点

1. **同一句子出现多次目标字**：当前代码使用 `matches[0]`，如果一句话里有多个“月”，只会取第一个。若需分析特定位置的“月”，可传入字符索引或遍历 `matches`。
2. **多层隐状态融合**：实际应用中，有时会拼接或平均最后 4 层的 `hidden_states`（需在调用模型时传 `output_hidden_states=True`），在部分语义任务上表现优于单取最后一层。
3. **各向异性（Anisotropy）现象**：BERT 词向量空间往往存在一定程度的各向异性，不同句子间向量的余弦相似度整体偏高；比较时更关注**相对大小**（哪两句更接近），而非绝对数值。
