import os
import numpy as np
from gensim.models import KeyedVectors, Word2Vec
from sklearn.metrics.pairwise import cosine_similarity

# 1. Word2Vec 训练（示例：Skip-gram sg=1, 负采样 negative=5）
sentences = [
    ["猫", "喜欢", "晒太阳"],
    ["狗", "是", "人类", "最好的", "朋友"],
    ["猫", "和", "狗", "是", "常见", "的", "宠物"],
    ["宠物", "可以", "给", "人", "带来", "快乐"],
]

word2vec_model = Word2Vec(
    sentences=sentences,
    vector_size=50,
    window=3,
    min_count=1,
    sg=1,          # 1 表示 Skip-gram，0 表示 CBOW
    negative=5,    # 负采样个数
    workers=4,
    seed=42,
)

print("Word2Vec '猫' 向量前5维:", word2vec_model.wv["猫"][:5])
print(f"'猫' 和 '狗' 的相似度: {word2vec_model.wv.similarity('猫', '狗'):.4f}")
print("与 '宠物' 最相似的词:", word2vec_model.wv.most_similar("宠物", topn=3))

# 2. 加载预训练 GloVe 并对比相似度
glove_path = "glove.6B.50d.txt"
glove_kv = None

if os.path.exists(glove_path):
    # gensim 4.x 支持直接加载无表头的 GloVe 文本文件
    glove_kv = KeyedVectors.load_wordvec_format(
        glove_path, binary=False, no_header=True
    )
    if "cat" in glove_kv and "dog" in glove_kv:
        sim_builtin = glove_kv.similarity("cat", "dog")
        sim_sklearn = cosine_similarity(
            [glove_kv["cat"]], [glove_kv["dog"]]
        )[0][0]
        print(f"\nGloVe 'cat' 和 'dog' 相似度 (gensim): {sim_builtin:.4f}")
        print(f"GloVe 'cat' 和 'dog' 相似度 (sklearn): {sim_sklearn:.4f}")
else:
    print(f"\n未找到 {glove_path}，跳过 GloVe 对比。")
