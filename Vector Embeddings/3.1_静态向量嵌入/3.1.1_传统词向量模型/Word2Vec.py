import os
import gensim.downloader as api
from gensim.models import KeyedVectors, Word2Vec
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


def train_word2vec_demo(sg: int = 1) -> Word2Vec:
  """使用中文示例语料训练 Word2Vec 模型（sg=1 为 Skip-gram，sg=0 为 CBOW）。"""
  sentences = [
      ["猫", "喜欢", "晒太阳"],
      ["狗", "是", "人类", "最好的", "朋友"],
      ["猫", "和", "狗", "是", "常见", "的", "宠物"],
      ["宠物", "可以", "给", "人", "带来", "快乐"],
  ]

  model = Word2Vec(
      sentences=sentences,
      vector_size=50,
      window=3,
      min_count=1,
      sg=sg,
      negative=5,
      workers=4,
      seed=42,
  )

  mode_name = "Skip-gram" if sg == 1 else "CBOW"
  print(f"=== 1. Word2Vec 训练结果（{mode_name}）===")
  print("'猫' 向量前 5 维:", np.round(model.wv["猫"][:5], 6))
  print(f"'猫' 和 '狗' 的余弦相似度: {model.wv.similarity('猫', '狗'):.4f}")
  print("与 '宠物' 最相似的词:", model.wv.most_similar("宠物", topn=3))
  return model


def generate_mock_glove(
    output_path: str = "glove.6B.50d.txt", dim: int = 50, seed: int = 42
) -> str:
  """生成用于本地流程测试的模拟 GloVe 文本文件（词 + 空格分隔向量）。"""
  rng = np.random.default_rng(seed)

  clusters = {
      "animal": ["cat", "dog", "pet", "animal", "kitten", "puppy"],
      "royalty_m": ["king", "man", "prince"],
      "royalty_f": ["queen", "woman", "princess"],
      "tech": ["model", "vector", "data", "code"],
  }

  vocab = [w for words in clusters.values() for w in words] + [
      "the",
      "a",
      "is",
      "are",
      "and",
      "of",
      "to",
      "in",
      "with",
      "for",
  ]

  vectors = {word: rng.normal(0.0, 0.3, size=dim) for word in vocab}

  for words in clusters.values():
    base = rng.normal(0.0, 0.8, size=dim)
    for w in words:
      vectors[w] = base + rng.normal(0.0, 0.08, size=dim)

  if all(k in vectors for k in ("king", "man", "woman", "queen")):
    vectors["queen"] = (
        vectors["king"]
        - vectors["man"]
        + vectors["woman"]
        + rng.normal(0.0, 0.02, size=dim)
    )

  with open(output_path, "w", encoding="utf-8") as f:
    for word, vec in vectors.items():
      vec_str = " ".join(f"{x:.6f}" for x in vec)
      f.write(f"{word} {vec_str}\n")

  print(f"[测试文件] 已生成模拟 GloVe 文件: {output_path}")
  return output_path


def load_glove_kv(glove_path: str) -> KeyedVectors:
  """兼容加载无表头的 GloVe 文本文件（gensim 4.x 支持 no_header=True）。"""
  try:
    return KeyedVectors.load_word2vec_format(
        glove_path, binary=False, no_header=True
    )
  except TypeError:
    # 若处于旧版 gensim（如 3.x），先在临时文件中写入词数与维度表头再加载
    with open(glove_path, "r", encoding="utf-8") as f:
      lines = [line.strip() for line in f if line.strip()]
    vocab_size = len(lines)
    dim = len(lines[0].split()) - 1 if vocab_size > 0 else 0
    temp_path = glove_path + ".w2v.tmp"
    with open(temp_path, "w", encoding="utf-8") as out:
      out.write(f"{vocab_size} {dim}\n")
      for line in lines:
        out.write(line + "\n")
    try:
      return KeyedVectors.load_word2vec_format(temp_path, binary=False)
    finally:
      if os.path.exists(temp_path):
        os.remove(temp_path)


def load_or_prepare_glove(
    glove_path: str = "glove.6B.50d.txt",
    auto_download: bool = False,
    fallback_to_mock: bool = True,
) -> KeyedVectors | None:
  """加载本地 GloVe 向量；若不存在，可根据开关尝试官方下载或生成本地测试文件。"""
  if os.path.exists(glove_path):
    print(f"[加载] 发现本地文件 {glove_path}，正在读取...")
    return load_glove_kv(glove_path)

  if auto_download:
    try:
      print("[下载] 正在通过 gensim 下载 glove-wiki-gigaword-50...")
      kv = api.load("glove-wiki-gigaword-50")
      kv.save_word2vec_format(glove_path, binary=False, write_header=False)
      print(f"[下载完成] 已保存至 {glove_path}")
      return kv
    except Exception as exc:
      print(f"[下载失败] 无法自动下载官方模型: {exc}")

  if fallback_to_mock:
    generate_mock_glove(output_path=glove_path, dim=50, seed=42)
    return load_glove_kv(glove_path)

  return None


def compare_glove_embeddings(glove_kv: KeyedVectors | None) -> None:
  """对 GloVe 词向量进行相似度与词类比测试。"""
  print("\n=== 2. GloVe 词向量分析 ===")
  if glove_kv is None:
    print("未加载任何 GloVe 向量，跳过对比。")
    return

  print("词表大小:", len(glove_kv))
  if "dog" in glove_kv:
    print("'dog' 向量前 5 维:", np.round(glove_kv["dog"][:5], 6))

  if "cat" in glove_kv and "dog" in glove_kv:
    sim_gensim = glove_kv.similarity("cat", "dog")
    sim_sklearn = cosine_similarity([glove_kv["cat"]], [glove_kv["dog"]])[0][0]
    print(f"'cat' 和 'dog' 相似度 (gensim):  {sim_gensim:.4f}")
    print(f"'cat' 和 'dog' 相似度 (sklearn): {sim_sklearn:.4f}")

  if all(w in glove_kv for w in ("king", "man", "woman")):
    analogy = glove_kv.most_similar(
        positive=["king", "woman"], negative=["man"], topn=3
    )
    print("'king' - 'man' + 'woman' 最接近:", analogy)


if __name__ == "__main__":
  w2v_model = train_word2vec_demo(sg=1)
  glove_vectors = load_or_prepare_glove(
      glove_path="glove.6B.50d.txt",
      auto_download=False,
      fallback_to_mock=True,
  )
  compare_glove_embeddings(glove_vectors)
