Dynamic embeddings support context sensitivity and semantic consistency.cy代码通过 `bert-base-uncased` 提取词级上下文向量与句级平均池化向量，并用余弦相似度对比**多义词在跨语境与同类语境下的变化**（上下文敏感性），以及**不同句子中相近语义表达的向量对齐程度**（语义一致性）。整体流程分为模型初始化、句子编码、词/句向量提取和相似度计算四个部分。

---

## 一、 初始化与测试语料设计

```python
model_name = "bert-base-uncased"
tokenizer = BertTokenizerFast.from_pretrained(model_name)
model = BertModel.from_pretrained(model_name).eval()

```

* **`BertTokenizerFast`**：基于 Rust 的快速分词器，相比纯 Python 分词器速度更快，且提供 `word_ids()` 方法，能把 WordPiece 子词映射回原句中的词索引。
* **`.eval()`**：关闭 Dropout 层，确保推理结果确定、可复现。
* **四句对照语料**：
* `sentence1`（`"The bank will provide financial support."`）与 `sentence2`（`"The children played near the river bank."`）：`"bank"` 分别指金融银行和河岸，用于观察跨语境向量偏移。
* `sentence4`（`"The central bank announced a new lending policy."`）：`"bank"` 再次处于金融/借贷语境，作为同类语境对照。
* `sentence1` 与 `sentence3`（`"The institution aims to support local communities."`）：均包含“提供支持/帮扶”语义，用于观察词级与句级的语义一致性。



---

## 二、 句子编码函数 `encode_sentence`

```python
def encode_sentence(sentence: str, max_length: int = 128):
    encoded = tokenizer(
        sentence,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
    )
    word_ids = encoded.word_ids(batch_index=0)
    with torch.no_grad():
        outputs = model(**encoded)
    hidden_state = outputs.last_hidden_state[0]
    attention_mask = encoded["attention_mask"][0]
    return hidden_state, attention_mask, word_ids

```

* **`with torch.no_grad():`**：禁用梯度计算，减少显存/内存占用并提升推理效率。
* **`outputs.last_hidden_state[0]`**：取出第 0 条样本的最后一层隐藏状态，形状为 `[seq_len, 768]`（`bert-base` 隐藏维度为 `768`）。
* **`word_ids`**：长度为 `seq_len` 的列表；特殊符号（如 `[CLS]`、`[SEP]`）对应 `None`，普通词对应的子词共享同一个整数 `word_id`。

---

## 三、 词级与句级嵌入提取

### 1. 词级向量 `get_word_embedding`

* 通过 `word_ids` 将属于同一个词的子词下标分组（`word_to_indices`）。
* 去掉 WordPiece 子词的 `"##"` 前缀拼接成完整词并与 `target_word.lower()` 比对，找到目标词对应的全部 token 索引后取均值（`hidden_state[idx_list].mean(dim=0)`）。
* 相比直接取 `torch.where(...)[0][0]`，这种方式既能兼容多子词切分，也能在未命中时抛出明确的 `ValueError`。

### 2. 句级向量 `get_sentence_embedding`

* 构造 `valid_mask`，仅保留有效内容 token（`attention_mask == 1` 且 `word_ids is not None`），排除 `[CLS]`、`[SEP]` 与 `[PAD]`。
* 对有效 token 的隐藏状态做加权求和再除以有效数量（Mean Pooling），得到整句的固定维度向量。

---

## 四、 余弦相似度评估与输出

```python
sim_bank_diff_ctx = cosine_similarity([bank_s1], [bank_s2])[0][0]
sim_bank_same_ctx = cosine_similarity([bank_s1], [bank_s4])[0][0]
sim_support_align = cosine_similarity([support_s1], [support_s3])[0][0]
sim_sent_1_3 = cosine_similarity([sent1_vec], [sent3_vec])[0][0]

```

余弦相似度衡量两个向量在高维空间中的夹角余弦（取值范围 `[-1, 1]`），数值越高表示向量指向越一致：

| 对比项 | 比较对象 | 观察目的 |
| --- | --- | --- |
| `sim_bank_diff_ctx` vs `sim_bank_same_ctx` | 金融 `bank` vs 河岸 `bank`；金融 `bank` vs 央行 `bank` | 验证自注意力随上下文动态调整词向量的**上下文敏感性** |
| `sim_support_align` | 句1 `support` vs 句3 `support` | 验证相近支持语境下词级表征的**语义一致性** |
| `sim_sent_1_3` | 句1 句向量 vs 句3 句向量 | 验证整体句义层面的向量对齐程度 |

---
## 五、 运行结果
<img width="610" height="360" alt="def3635f-85bb-4da1-8485-7fd33429a79d" src="https://github.com/user-attachments/assets/6eb8ab11-aa12-414b-b1bb-ccc9e607d395" />
