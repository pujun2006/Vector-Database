import numpy as np
import torch
from sklearn.metrics.pairwise import cosine_similarity
from transformers import BertModel, BertTokenizer
from transformers.utils import logging as hf_logging

# 减少模型加载时的非致命结构头提示
hf_logging.set_verbosity_error()

# 1. 加载中文预训练 BERT 模型与分词器，并切换至评估模式
model_name = "bert-base-chinese"
tokenizer = BertTokenizer.from_pretrained(model_name)
model = BertModel.from_pretrained(model_name).eval()

# 2. 选用真正包含“月”字的句子（均取自《荷塘月色》）：
# - s1: “月光”如流水倾泻在叶子和花上
# - s2: “月色”朦胧在水气里
# - s3: “满月”与淡淡的云
s1 = "月光如流水一般，静静地泻在这一片叶子和花上。"
s2 = "月色便朦胧在这水气里。树梢上隐隐约约的是一带远山，只有些大意罢了。"
s3 = "虽然是满月，天上却有一层淡淡的云，所以不能朗照；但我以为这恰是到了好处——酣眠固不可少，小睡也别有风味的。"


def get_char_embedding(sentence: str, target_char: str, tokenizer, model) -> np.ndarray:
    """安全提取目标单字在句子中的最后一层上下文向量"""
    if len(target_char) != 1:
        raise ValueError("bert-base-chinese 以单字为主要 token 粒度，请传入单个汉字。")

    target_id = tokenizer.convert_tokens_to_ids(target_char)
    if target_id == tokenizer.unk_token_id:
        raise ValueError(f"字符 '{target_char}' 不在词表中，映射为 [UNK]。")

    inputs = tokenizer(sentence, return_tensors="pt", truncation=True, max_length=128)
    input_ids = inputs["input_ids"][0]

    matches = (input_ids == target_id).nonzero(as_tuple=True)[0]
    if len(matches) == 0:
        raise ValueError(f"在句子 '{sentence}' 中未找到字 '{target_char}'")

    token_index = int(matches[0].item())

    with torch.no_grad():
        outputs = model(**inputs)
        # 形状: [batch_size, seq_len, hidden_size]
        vec = outputs.last_hidden_state[0, token_index, :].cpu().numpy()

    return vec


# 3. 提取“月”在不同语境中的上下文向量
vec_s1 = get_char_embedding(s1, "月", tokenizer, model)
vec_s2 = get_char_embedding(s2, "月", tokenizer, model)
vec_s3 = get_char_embedding(s3, "月", tokenizer, model)

# 4. 计算余弦相似度
sim_1_2 = cosine_similarity([vec_s1], [vec_s2])[0][0]
sim_1_3 = cosine_similarity([vec_s1], [vec_s3])[0][0]
sim_2_3 = cosine_similarity([vec_s2], [vec_s3])[0][0]

print(f"“月”（句1 月光泻叶）与“月”（句2 月色朦胧）余弦相似度: {sim_1_2:.4f}")
print(f"“月”（句1 月光泻叶）与“月”（句3 满月轻云）余弦相似度: {sim_1_3:.4f}")
print(f"“月”（句2 月色朦胧）与“月”（句3 满月轻云）余弦相似度: {sim_2_3:.4f}\n")

print("“月”在句1中的向量（前 5 维）:", np.round(vec_s1[:5], 4))
print("“月”在句2中的向量（前 5 维）:", np.round(vec_s2[:5], 4))
print("“月”在句3中的向量（前 5 维）:", np.round(vec_s3[:5], 4))
