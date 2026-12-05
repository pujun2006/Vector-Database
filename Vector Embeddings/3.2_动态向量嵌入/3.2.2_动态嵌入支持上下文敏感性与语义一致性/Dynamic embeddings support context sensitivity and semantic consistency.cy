import numpy as np
import torch
from sklearn.metrics.pairwise import cosine_similarity
from transformers import BertModel, BertTokenizerFast

# 1. 加载分词器与模型，切换至评估模式（关闭 Dropout）
model_name = "bert-base-uncased"
tokenizer = BertTokenizerFast.from_pretrained(model_name)
model = BertModel.from_pretrained(model_name).eval()

# 2. 构造测试句子：
# - sentence1 & sentence2: 多义词 "bank"（金融银行 vs. 河岸）-> 观察上下文敏感性
# - sentence1 & sentence3: "support"（均处于“提供支持/帮扶”语境）-> 观察语义一致性
# - sentence4: "bank" 再次出现在金融语境 -> 作为 "bank" 语义一致性的对照
sentence1 = "The bank will provide financial support."
sentence2 = "The children played near the river bank."
sentence3 = "The institution aims to support local communities."
sentence4 = "The central bank announced a new lending policy."


def encode_sentence(sentence: str, max_length: int = 128):
    """前向编码句子，返回 last_hidden_state、attention_mask 与 word_ids"""
    encoded = tokenizer(
        sentence,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
    )
    word_ids = encoded.word_ids(batch_index=0)
    with torch.no_grad():
        outputs = model(**encoded)
    # hidden_state 形状: [seq_len, hidden_size]
    hidden_state = outputs.last_hidden_state[0]
    attention_mask = encoded["attention_mask"][0]
    return hidden_state, attention_mask, word_ids


def get_word_embedding(sentence: str, target_word: str) -> np.ndarray:
    """
    安全提取目标词在句子中的上下文向量：
    通过 word_ids 找到匹配词对应的所有 subword 索引并取均值，
    避免单取首 subword 丢失后缀语义，也避免 torch.where 直接取 [0][0] 报错。
    """
    hidden_state, _, word_ids = encode_sentence(sentence)
    tokens = tokenizer.convert_ids_to_tokens(
        tokenizer(sentence, add_special_tokens=True)["input_ids"]
    )
    target_lower = target_word.lower()

    # 按 word_id 分组还原原句中的词及其对应的 token 索引列表
    word_to_indices = {}
    for token_idx, w_id in enumerate(word_ids):
        if w_id is not None:
            word_to_indices.setdefault(w_id, []).append(token_idx)

    # 拼接每个词的 subword 片段（去掉 WordPiece 的 "##" 前缀）以匹配 target_word
    for _, idx_list in word_to_indices.items():
        reconstructed = "".join(
            tok[2:] if tok.startswith("##") else tok
            for tok in (tokens[i] for i in idx_list)
        ).lower()
        if reconstructed == target_lower:
            vec = hidden_state[idx_list].mean(dim=0)
            return vec.cpu().numpy()

    raise ValueError(f"在句子 '{sentence}' 中未找到完整匹配词 '{target_word}'")


def get_sentence_embedding(sentence: str) -> np.ndarray:
    """计算有效 token（排除 [CLS]/[SEP]/[PAD]）的 Mean Pooling 句向量"""
    hidden_state, attention_mask, word_ids = encode_sentence(sentence)
    valid_mask = torch.tensor(
        [
            1.0 if (attention_mask[i].item() == 1 and word_ids[i] is not None) else 0.0
            for i in range(len(word_ids))
        ],
        dtype=hidden_state.dtype,
    ).unsqueeze(-1)

    summed = (hidden_state * valid_mask).sum(dim=0)
    count = valid_mask.sum().clamp(min=1.0)
    return (summed / count).cpu().numpy()


# 3. 提取词向量
bank_s1 = get_word_embedding(sentence1, "bank")      # 金融语境
bank_s2 = get_word_embedding(sentence2, "bank")      # 河岸语境
bank_s4 = get_word_embedding(sentence4, "bank")      # 金融语境（对照）

support_s1 = get_word_embedding(sentence1, "support")  # 金融支持语境
support_s3 = get_word_embedding(sentence3, "support")  # 社区支持语境

# 4. 计算余弦相似度
sim_bank_diff_ctx = cosine_similarity([bank_s1], [bank_s2])[0][0]
sim_bank_same_ctx = cosine_similarity([bank_s1], [bank_s4])[0][0]
sim_support_align = cosine_similarity([support_s1], [support_s3])[0][0]

sent1_vec = get_sentence_embedding(sentence1)
sent3_vec = get_sentence_embedding(sentence3)
sim_sent_1_3 = cosine_similarity([sent1_vec], [sent3_vec])[0][0]

print("=== 1. 上下文敏感性对比（多义词 'bank'）===")
print(f"'bank' 跨语境（金融 vs 河岸）相似度: {sim_bank_diff_ctx:.4f}")
print(f"'bank' 同类语境（金融 vs 央行借贷）相似度: {sim_bank_same_ctx:.4f}\n")

print("=== 2. 语义一致性对比（'support' 与句级语义）===")
print(f"'support' 在支持类语境（句1 vs 句3）相似度: {sim_support_align:.4f}")
print(f"句1 与 句3 整体 Mean Pooling 相似度: {sim_sent_1_3:.4f}\n")

print("=== 3. 向量片段预览（前 5 维）===")
print("bank (句1 金融):", np.round(bank_s1[:5], 4))
print("bank (句2 河岸):", np.round(bank_s2[:5], 4))
print("support (句1): ", np.round(support_s1[:5], 4))
print("support (句3): ", np.round(support_s3[:5], 4))
