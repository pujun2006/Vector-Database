import numpy as np
import torch
from sklearn.metrics.pairwise import cosine_similarity
from transformers import BertModel, BertTokenizer

# 1. 加载中文预训练 BERT 模型与分词器，并切换至评估模式（关闭 Dropout）
model_name = "bert-base-chinese"
tokenizer = BertTokenizer.from_pretrained(model_name)
model = BertModel.from_pretrained(model_name).eval()

# 2. 构造测试句子（均取自《荷塘月色》）：
# - sentence1 & sentence2: "月" 处于不同句法与画面语境（“月光如流水……” vs. “月色便朦胧在这水气里。”）
# - sentence3: "月" 再次处于夜间月色描写语境 -> 作为“相近语境”对照
sentence1 = "月光如流水一般，静静地泻在这一片叶子和花上。"
sentence2 = "但光与影有着和谐的旋律，如梵婀玲上奏着的名曲。"
sentence3 = "树梢上隐隐约约的是一带远山，只有些大意罢了。树缝里也漏着一两点路灯光，没精打采的，是渴睡人的眼。"

# 替换为两句都明确含“月”的句子，并加入“月色”对照句
s_moonlight = "月光如流水一般，静静地泻在这一片叶子和花上。"
s_moonlight_ref = "微风过处，送来缕缕清香，仿佛远处高楼上渺茫的歌声似的；这时候叶子与花也有一丝的颤动，像闪电般，霎时传过荷塘的那边去了。"
s_moon_cloud = "薄薄的青雾浮起在荷塘里。叶子和花仿佛在牛乳中洗过一样；又像笼着轻纱的梦。虽然是满月，天上却有一层淡淡的云，所以不能朗照；但我以为这恰是到了好处——酣眠固不可少，小睡也别有风味的。"


def get_char_embedding(sentence: str, target_char: str, tokenizer, model) -> np.ndarray:
    """
    安全提取目标单字在句子中的最后一层上下文向量：
    若目标字不存在则抛出明确异常；若出现多次则默认取首个出现位置（也可按需指定 occurrence）。
    """
    if len(target_char) != 1:
        raise ValueError("bert-base-chinese 以单字为主要 token 粒度，请传入单个汉字。")

    target_id = tokenizer.convert_tokens_to_ids(target_char)
    unk_id = tokenizer.unk_token_id
    if target_id == unk_id:
        raise ValueError(f"字符 '{target_char}' 不在词表中，映射为 [UNK]。")

    inputs = tokenizer(sentence, return_tensors="pt", truncation=True, max_length=128)
    input_ids = inputs["input_ids"][0]

    matches = (input_ids == target_id).nonzero(as_tuple=True)[0]
    if len(matches) == 0:
        raise ValueError(f"在句子 '{sentence}' 中未找到字 '{target_char}'")

    token_index = int(matches[0].item())

    with torch.no_grad():
        outputs = model(**inputs)
        # outputs.last_hidden_state 形状: [batch_size, seq_len, hidden_size]
        vec = outputs.last_hidden_state[0, token_index, :].cpu().numpy()

    return vec


# 3. 提取“月”在不同句子中的上下文向量
vec_moon_1 = get_char_embedding(s_moonlight, "月", tokenizer, model)
vec_moon_2 = get_char_embedding(s_moonlight_ref, "月", tokenizer, model)
vec_moon_3 = get_char_embedding(s_moon_cloud, "月", tokenizer, model)

# 4. 计算余弦相似度
sim_1_3 = cosine_similarity([vec_moon_1], [vec_moon_3])[0][0]
sim_2_3 = cosine_similarity([vec_moon_2], [vec_moon_3])[0][0]

print(f"“月”（句1 月光泻叶）与“月”（句3 满月轻云）余弦相似度: {sim_1_3:.4f}")
print(f"“月”（句2 荷塘颤动）与“月”（句3 满月轻云）余弦相似度: {sim_2_3:.4f}\n")

print("“月”在句1中的向量（前 5 维）:", np.round(vec_moon_1[:5], 4))
print("“月”在句3中的向量（前 5 维）:", np.round(vec_moon_3[:5], 4))
