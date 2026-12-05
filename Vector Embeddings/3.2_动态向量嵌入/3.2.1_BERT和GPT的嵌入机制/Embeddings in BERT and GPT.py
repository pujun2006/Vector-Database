import torch
from transformers import AutoTokenizer, BertModel, GPT2Model
from sklearn.metrics.pairwise import cosine_similarity

# 1. 加载 BERT 与 GPT-2（注意：此处使用 AutoTokenizer 兼容两类模型，并切到 eval 模式）
bert_name = "bert-base-uncased"
gpt_name = "gpt2"

bert_tokenizer = AutoTokenizer.from_pretrained(bert_name)
bert_model = BertModel.from_pretrained(bert_name).eval()

gpt_tokenizer = AutoTokenizer.from_pretrained(gpt_name)
gpt_model = GPT2Model.from_pretrained(gpt_name).eval()

sentence1 = "The bank will provide a loan to the customer."
sentence2 = "The river bank was full of flowers during spring."


def find_target_token_index(sentence: str, target_word: str, tokenizer) -> int:
    """
    安全定位 target_word 在编码序列中的首个匹配位置：
    1) 优先匹配带前导空格的形式（适配 GPT-2 等 BPE 分词器）；
    2) 退回匹配无空格形式（适配 BERT 等分词器或句首词）；
    3) 若未找到则抛出明确异常，避免静默取错下标。
    """
    encoded = tokenizer(sentence, return_tensors="pt")
    input_ids = encoded["input_ids"][0]

    candidates = []
    for variant in (f" {target_word}", target_word):
        token_ids = tokenizer.encode(variant, add_special_tokens=False)
        if token_ids:
            # 取该词的首个 subword id 进行匹配
            first_id = token_ids[0]
            matches = (input_ids == first_id).nonzero(as_tuple=True)[0]
            if len(matches) > 0:
                candidates.append(int(matches[0].item()))

    if not candidates:
        raise ValueError(f"在句子中未找到词 '{target_word}' 的对应 token: {sentence}")

    return candidates[0]


def get_contextual_word_embedding(sentence: str, target_word: str, tokenizer, model):
    """提取指定词在上下文中的最后一层隐藏状态向量（1D numpy 数组）"""
    inputs = tokenizer(sentence, return_tensors="pt", truncation=True, max_length=128)
    idx = find_target_token_index(sentence, target_word, tokenizer)

    with torch.no_grad():
        outputs = model(**inputs)
        # outputs.last_hidden_state 形状为: [batch_size, seq_len, hidden_size]
        vec = outputs.last_hidden_state[0, idx, :].cpu().numpy()

    return vec


# 2. 提取 BERT 词嵌入并计算相似度
bert_vec1 = get_contextual_word_embedding(sentence1, "bank", bert_tokenizer, bert_model)
bert_vec2 = get_contextual_word_embedding(sentence2, "bank", bert_tokenizer, bert_model)
bert_sim = cosine_similarity([bert_vec1], [bert_vec2])[0][0]

# 3. 提取 GPT-2 词嵌入并计算相似度
gpt_vec1 = get_contextual_word_embedding(sentence1, "bank", gpt_tokenizer, gpt_model)
gpt_vec2 = get_contextual_word_embedding(sentence2, "bank", gpt_tokenizer, gpt_model)
gpt_sim = cosine_similarity([gpt_vec1], [gpt_vec2])[0][0]

print(f"[BERT] 'bank' 在两句中的余弦相似度: {bert_sim:.4f}")
print(f"[BERT] 句1向量前5维: {bert_vec1[:5]}")
print(f"[BERT] 句2向量前5维: {bert_vec2[:5]}\n")

print(f"[GPT-2] 'bank' 在两句中的余弦相似度: {gpt_sim:.4f}")
print(f"[GPT-2] 句1向量前5维: {gpt_vec1[:5]}")
print(f"[GPT-2] 句2向量前5维: {gpt_vec2[:5]}")
