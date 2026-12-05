from gensim.models import Word2Vec
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# 1. 固定随机种子，保证实验可复现
SEED = 42
np.random.seed(SEED)

# 2. 扩充后的示例语料（实际生产应替换为大规模脱敏领域语料与预训练通用词向量）
general_corpus = [
    ["猫", "喜欢", "在", "阳台", "晒太阳"],
    ["狗", "是", "人类", "忠诚", "的", "伙伴"],
    ["宠物", "需要", "定期", "梳理", "毛发", "和", "接种"],
    ["天气", "晴朗", "适合", "外出", "散步"],
    ["周末", "大家", "一起", "去", "公园", "露营"],
    ["超市", "里的", "新鲜", "水果", "和", "蔬菜", "很", "受欢迎"],
    ["阅读", "书籍", "可以", "拓宽", "知识", "边界"],
    ["火车", "和", "高铁", "是", "常见", "的", "出行", "方式"],
] * 20

medical_corpus = [
    ["患者", "接受", "头部", "CT", "检查", "以", "评估", "颅内", "情况"],
    ["MRI", "常", "用于", "软组织", "和", "神经", "系统", "病变", "诊断"],
    ["心电图", "用于", "记录", "心脏", "电活动", "与", "心律"],
    ["医生", "建议", "针对", "腰椎", "进行", "MRI", "扫描"],
    ["CT", "和", "MRI", "都是", "临床", "常见", "的", "医学", "成像", "技术"],
    ["增强", "CT", "扫描", "有助于", "观察", "病灶", "血供", "特征"],
    ["胸部", "CT", "检查", "可", "辅助", "筛查", "肺部", "结节"],
    ["颅脑", "MRI", "扫描", "对", "早期", "缺血灶", "具有", "较高", "分辨率"],
    ["患者", "出现", "胸闷", "心悸", "需", "完善", "心电图", "与", "心肌", "标志物", "检查"],
    ["影像科", "医生", "结合", "CT", "与", "MRI", "结果", "出具", "诊断", "报告"],
] * 25

# 3. 训练基础通用模型
base_model = Word2Vec(
    sentences=general_corpus,
    vector_size=100,
    window=5,
    min_count=1,
    sg=1,          # Skip-gram 对低频词与专业共现通常更敏感
    workers=4,
    seed=SEED,
    epochs=20,
)

# 4. 领域语料继续训练（Continue Training）：先更新词表，再继续训练
domain_model = Word2Vec(
    vector_size=100,
    window=5,
    min_count=1,
    sg=1,
    workers=4,
    seed=SEED,
)
domain_model.build_vocab(general_corpus)
domain_model.train(
    general_corpus,
    total_examples=domain_model.corpus_count,
    epochs=15,
)

# 扩充医疗领域词表并继续训练（update=True 表示增量更新词表）
domain_model.build_vocab(medical_corpus, update=True)
domain_model.train(
    medical_corpus,
    total_examples=domain_model.corpus_count,
    epochs=25,
)


def safe_similarity(model: Word2Vec, word_a: str, word_b: str):
    """安全计算两个词的余弦相似度；若任一词不在词表中则返回 None。"""
    wv = model.wv
    if word_a not in wv or word_b not in wv:
        return None
    vec_a = wv[word_a].reshape(1, -1)
    vec_b = wv[word_b].reshape(1, -1)
    return float(cosine_similarity(vec_a, vec_b)[0][0])


def safe_most_similar(model: Word2Vec, word: str, topn: int = 5):
    """安全查询最相近词；未登录词返回空列表。"""
    if word not in model.wv:
        return []
    return model.wv.most_similar(word, topn=topn)


print("=== 1. 词汇覆盖与相似度对比 ===")
for w1, w2 in [("CT", "MRI"), ("MRI", "扫描"), ("心电图", "心脏")]:
    sim_base = safe_similarity(base_model, w1, w2)
    sim_dom = safe_similarity(domain_model, w1, w2)
    print(f"({w1}, {w2}) -> 通用模型: {sim_base} | 领域增量模型: {sim_dom:.4f}" if sim_dom is not None else "")

print("\n=== 2. 领域模型近邻词检索 ===")
for query_word in ["CT", "MRI", "心电图"]:
    neighbors = safe_most_similar(domain_model, query_word, topn=3)
    print(f"与 '{query_word}' 最相近的词: {neighbors}")


# 5. 下游任务评测示例：基于词向量均值的短语/句子意图分类对比
def sentence_embedding(model: Word2Vec, tokens: list[str], dim: int = 100) -> np.ndarray:
    """对句子中已登录词向量求平均；若全为 OOV 则返回零向量。"""
    vecs = [model.wv[tok] for tok in tokens if tok in model.wv]
    if not vecs:
        return np.zeros(dim, dtype=np.float32)
    return np.mean(vecs, axis=0)


train_data = [
    (["头部", "CT", "检查"], 1),        # 1: 医学检查/影像诊断
    (["腰椎", "MRI", "扫描"], 1),
    (["胸部", "CT", "筛查"], 1),
    (["记录", "心脏", "心律"], 1),
    (["颅脑", "MRI", "诊断"], 1),
    (["阳台", "晒太阳", "散步"], 0),    # 0: 日常生活/非医疗
    (["公园", "露营", "外出"], 0),
    (["购买", "新鲜", "水果"], 0),
    (["阅读", "书籍", "知识"], 0),
    (["高铁", "出行", "周末"], 0),
]

test_data = [
    (["增强", "CT", "扫描"], 1),
    (["心电图", "评估", "心律"], 1),
    (["日常", "散步", "晒太阳"], 0),
    (["超市", "购买", "蔬菜"], 0),
]

X_train_base = np.vstack([sentence_embedding(base_model, toks, 100) for toks, _ in train_data])
y_train = np.array([label for _, label in train_data])
X_test_base = np.vstack([sentence_embedding(base_model, toks, 100) for toks, _ in test_data])

X_train_dom = np.vstack([sentence_embedding(domain_model, toks, 100) for toks, _ in train_data])
y_test = np.array([label for _, label in test_data])
X_test_dom = np.vstack([sentence_embedding(domain_model, toks, 100) for toks, _ in test_data])

clf_base = LogisticRegression(random_state=SEED).fit(X_train_base, y_train)
clf_dom = LogisticRegression(random_state=SEED).fit(X_train_dom, y_train)

acc_base = accuracy_score(y_test, clf_base.predict(X_test_base))
acc_dom = accuracy_score(y_test, clf_dom.predict(X_test_dom))

print("\n=== 3. 下游分类任务评测 ===")
print(f"通用词向量平均特征准确率: {acc_base:.2%}")
print(f"领域继续训练词向量平均特征准确率: {acc_dom:.2%}")

# 6. 导出归一化向量矩阵（便于接入 FAISS / 余弦检索或下游推理）
domain_model.wv.fill_norms(force=True)
normed_vectors = domain_model.wv.get_normed_vectors()  # shape: (vocab_size, vector_size)
print(f"\n已导出归一化向量矩阵，形状: {normed_vectors.shape}")
