import re
import numpy as np
import torch
import torch.nn.functional as F
from transformers import BertModel, BertTokenizer
from transformers.utils import logging as hf_logging

hf_logging.set_verbosity_error()


def load_embedding_model(model_name: str = "bert-base-chinese"):
    """加载模型与分词器，配置推理模式。"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = BertTokenizer.from_pretrained(model_name)
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    model = BertModel.from_pretrained(model_name, torch_dtype=dtype).to(device)
    model.eval()
    return tokenizer, model, device


def detokenize_chinese(text: str) -> str:
    """清理 BertTokenizer.decode 在单字/标点间插入的多余空格，保留英文词间空格。"""
    # 去掉中日韩字符与标点之间的单空格
    text = re.sub(r"(?<=[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef])\s+(?=[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef])", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def split_text_sliding_window(
    text: str,
    tokenizer: BertTokenizer,
    max_tokens: int = 64,
    overlap: int = 12,
) -> list[dict]:
    """
    使用重叠滑窗将长文本切分为多个片段，返回每个片段的文本及起止 Token 索引。
    为 [CLS] 和 [SEP] 预留 2 个位置。
    """
    if max_tokens <= 2:
        raise ValueError("max_tokens 必须大于 2。")
    if overlap < 0 or overlap >= max_tokens - 2:
        raise ValueError("overlap 必须满足 0 <= overlap < max_tokens - 2。")

    cleaned_text = re.sub(r"\s+", " ", text).strip()
    if not cleaned_text:
        return []

    token_ids = tokenizer.encode(cleaned_text, add_special_tokens=False)
    content_window = max_tokens - 2
    step = content_window - overlap

    chunks: list[dict] = []
    chunk_id = 0

    for start in range(0, len(token_ids), step):
        end = min(start + content_window, len(token_ids))
        chunk_ids = token_ids[start:end]
        if not chunk_ids:
            break

        raw_decoded = tokenizer.decode(chunk_ids, skip_special_tokens=True)
        chunk_text = detokenize_chinese(raw_decoded)

        chunks.append(
            {
                "chunk_id": chunk_id,
                "start_token": start,
                "end_token": end,
                "token_count": len(chunk_ids),
                "text": chunk_text,
            }
        )
        chunk_id += 1

        if end >= len(token_ids):
            break

    return chunks


def masked_mean_pooling(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """按 attention_mask 对有效 Token 做均值池化并 L2 归一化。"""
    mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).to(last_hidden_state.dtype)
    sum_embeddings = torch.sum(last_hidden_state * mask_expanded, dim=1)
    sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
    pooled = sum_embeddings / sum_mask
    return F.normalize(pooled.float(), p=2, dim=1)


def generate_batch_embeddings(
    chunks: list[dict],
    tokenizer: BertTokenizer,
    model: BertModel,
    device: torch.device,
    max_length: int = 64,
    batch_size: int = 8,
) -> np.ndarray:
    """批量生成片段动态嵌入向量，返回形状 [num_chunks, hidden_size]。"""
    if not chunks:
        return np.empty((0, model.config.hidden_size), dtype=np.float32)

    texts = [c["text"] for c in chunks]
    all_vecs: list[np.ndarray] = []

    with torch.inference_mode():
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i : i + batch_size]
            encoded = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            input_ids = encoded["input_ids"].to(device)
            attention_mask = encoded["attention_mask"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            vecs = masked_mean_pooling(outputs.last_hidden_state, attention_mask)
            all_vecs.append(vecs.cpu().numpy())

    return np.vstack(all_vecs)


def compute_cross_segment_similarity(
    embeddings: np.ndarray,
    exclude_adjacent: bool = True,
    top_k: int = 5,
) -> tuple[np.ndarray, list[tuple[int, int, float]]]:
    """
    计算跨段余弦相似度矩阵，并返回排序后的跨段相似对 (i, j, score)。
    - exclude_adjacent=True 时，排除自身 (i == j) 以及相邻滑窗 (|i - j| <= 1)，
      避免因滑窗重叠共享 Token 导致虚高相似度。
    """
    n = embeddings.shape[0]
    sim_matrix = np.clip(embeddings @ embeddings.T, -1.0, 1.0)
    pairs: list[tuple[int, int, float]] = []

    for i in range(n):
        for j in range(i + 1, n):
            if exclude_adjacent and abs(i - j) <= 1:
                continue
            pairs.append((i, j, float(sim_matrix[i, j])))

    pairs.sort(key=lambda x: x[2], reverse=True)
    return sim_matrix, pairs[:top_k]


def main():
    model_name = "bert-base-chinese"
    tokenizer, model, device = load_embedding_model(model_name)

    # 构造较长文本，涵盖求学离家、异乡漂泊、回乡冷清及后续心境变化
    long_text = """
    我在十八岁上离开家到外地去求学，那时是感到相当的欢喜的。后来便在异乡漂泊多年，渐渐尝到客里悲秋的况味，变得寂寞起来。
    到了二十四五岁，又回到家里来，这时候不但回乡的欢喜，也有回乡的悲哀，因为不久便觉得冷清的很。
    村里的熟人大多改变了模样，旧日的玩伴也各自奔波，连老屋的院子也显得格外空旷。
    走在熟悉却又陌生的街巷上，听着风吹过屋檐的声音，心里涌起一种说不出的沧桑与怅惘。
    年轻时以为离开是为了奔赴更好的前程，如今重返故土，才明白时间不仅改变了风景，也改变了人与人之间的距离。
    """

    max_tokens = 64
    overlap = 12

    # 1. 长文本重叠滑窗切片
    chunks = split_text_sliding_window(long_text, tokenizer, max_tokens=max_tokens, overlap=overlap)
    print(f"共切分为 {len(chunks)} 个片段（窗口上限={max_tokens}, 重叠={overlap}）：\n")
    for c in chunks:
        print(
            f"[片段 {c['chunk_id'] + 1}] Token[{c['start_token']}:{c['end_token']}] "
            f"(长度={c['token_count']}): {c['text']}"
        )

    # 2. 批量提取动态嵌入
    embeddings = generate_batch_embeddings(
        chunks=chunks,
        tokenizer=tokenizer,
        model=model,
        device=device,
        max_length=max_tokens,
        batch_size=4,
    )

    # 3. 跨段相似度计算
    sim_matrix, top_cross_pairs = compute_cross_segment_similarity(
        embeddings=embeddings,
        exclude_adjacent=True,
        top_k=5,
    )

    print("\n完整余弦相似度矩阵（片段 1 ~ N）：")
    print(np.round(sim_matrix, 4))

    print("\n跨段高相似片段对（已排除自身与相邻重叠片段）：")
    if not top_cross_pairs:
        print("当前片段数量较少，暂无非相邻跨段组合。")
    else:
        for i, j, score in top_cross_pairs:
            print(f"- 片段 {i + 1} <-> 片段 {j + 1} | 相似度: {score:.4f}")
            print(f"    片段 {i + 1}: {chunks[i]['text'][:36]}...")
            print(f"    片段 {j + 1}: {chunks[j]['text'][:36]}...")


if __name__ == "__main__":
    main()
