import numpy as np
from sklearn.metrics.pairwise import cosine_similarity, euclidean_distances
from sklearn.manifold import TSNE

# 模拟两个语义相近的句子
sentence_1 = "猫在树上睡觉"
sentence_2 = "猫在阳光下打盹"

# 模拟词嵌入表示（5维向量）
np.random.seed(42)
word_embeddings = {
    "猫": np.random.rand(5),
    "在": np.random.rand(5),
    "树上": np.random.rand(5),
    "睡觉": np.random.rand(5),
    "阳光下": np.random.rand(5),
    "打盹": np.random.rand(5),
}

# 简单最大正向匹配分词（适用于当前词表；更通用场景可用 jieba）
def tokenize_by_vocab(sentence, vocab):
    tokens = []
    i = 0
    n = len(sentence)
    max_len = max((len(k) for k in vocab), default=1)
    while i < n:
        matched = None
        for length in range(min(max_len, n - i), 0, -1):
            piece = sentence[i : i + length]
            if piece in vocab:
                matched = piece
                break
        if matched is not None:
            tokens.append(matched)
            i += len(matched)
        else:
            i += 1
    return tokens

def sentence_to_vector(sentence, embeddings):
    words = tokenize_by_vocab(sentence, embeddings)
    vectors = [embeddings[w] for w in words if w in embeddings]
    if not vectors:
        raise ValueError(f"句子 '{sentence}' 未匹配到任何词向量，请检查词表或分词方式。")
    return np.mean(vectors, axis=0), words

tokens_1, vec_1 = None, None
vec_1, tokens_1 = sentence_to_vector(sentence_1, word_embeddings)
vec_2, tokens_2 = sentence_to_vector(sentence_2, word_embeddings)

print("句子1分词:", tokens_1)
print("句子2分词:", tokens_2)
print("句子1向量:", vec_1)
print("句子2向量:", vec_2)

# 计算欧氏距离和余弦相似度
euclidean_dist = euclidean_distances([vec_1], [vec_2])[0][0]
cos_sim = cosine_similarity([vec_1], [vec_2])[0][0]
print("\n欧氏距离:", euclidean_dist)
print("余弦相似度:", cos_sim)

# t-SNE 要求 perplexity < n_samples；仅有2个样本时需调整 perplexity 或补充更多样本
samples = np.vstack([vec_1, vec_2])
if len(samples) > 2:
    perp = min(30, len(samples) - 1)
    tsne = TSNE(n_components=2, perplexity=perp, random_state=42)
    low_dim_embeddings = tsne.fit_transform(samples)
    print("\n降维后的嵌入空间坐标:")
    print("句子1:", low_dim_embeddings[0])
    print("句子2:", low_dim_embeddings[1])
else:
    print("\n提示: 当前仅有 2 个句子向量，样本过少不适合 t-SNE 降维；增加更多句子向量后再运行 t-SNE。")

# 判断各维度绝对差值最大的位置
def analyze_error(vector1, vector2):
    diff = np.abs(vector1 - vector2)
    max_error_dim = int(np.argmax(diff))
    return max_error_dim, float(diff[max_error_dim])

error_dim, error_value = analyze_error(vec_1, vec_2)
print("\n最大差值所在维度:", error_dim)
print("差值大小:", error_value)
