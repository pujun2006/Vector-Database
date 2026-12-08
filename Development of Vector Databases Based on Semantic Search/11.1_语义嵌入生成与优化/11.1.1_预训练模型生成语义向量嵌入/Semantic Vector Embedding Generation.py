import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer


def get_device() -> torch.device:
    """自动选择可用计算设备。"""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_model_and_tokenizer(model_name: str = "BAAI/bge-small-en-v1.5"):
    """
    加载预训练嵌入模型和分词器。
    建议使用句向量/检索专用模型（如 BAAI/bge-small-en-v1.5），
    若需对比原生 BERT 表现，可传入 'bert-base-uncased'。
    """
    device = get_device()
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device)
    model.eval()
    return tokenizer, model, device


def mean_pooling(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """
    根据 attention_mask 对有效 token 做加权均值池化，排除 padding 干扰。
    """
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    sum_embeddings = torch.sum(last_hidden_state * input_mask_expanded, dim=1)
    sum_mask = torch.clamp(input_mask_expanded.sum(dim=1), min=1e-9)
    return sum_embeddings / sum_mask


def generate_embeddings(
    texts: list[str],
    tokenizer,
    model,
    device: torch.device,
    batch_size: int = 32,
    max_length: int = 128,
    normalize: bool = True,
) -> np.ndarray:
    """
    批量生成文本语义嵌入向量（默认输出 L2 归一化后的 numpy 数组）。
    """
    if not texts:
        return np.empty((0, model.config.hidden_size), dtype=np.float32)

    all_embeddings = []
    model.eval()

    with torch.no_grad():
        for start_idx in range(0, len(texts), batch_size):
            batch_texts = texts[start_idx : start_idx + batch_size]
            encoded = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            encoded = {k: v.to(device) for k, v in encoded.items()}

            outputs = model(**encoded)
            pooled = mean_pooling(outputs.last_hidden_state, encoded["attention_mask"])

            if normalize:
                pooled = F.normalize(pooled, p=2, dim=1)

            all_embeddings.append(pooled.cpu().numpy())

    return np.vstack(all_embeddings)


def main():
    texts = [
        "Semantic search finds relevant documents by meaning rather than exact keywords.",
        "Vector retrieval improves search results by understanding context and intent.",
        "Bake the butter and sugar together before adding eggs and flour.",
    ]

    tokenizer, model, device = load_model_and_tokenizer()
    embeddings = generate_embeddings(texts, tokenizer, model, device)

    print(f"Device: {device} | Embeddings shape: {embeddings.shape}")
    for i, (text, emb) in enumerate(zip(texts, embeddings), start=1):
        print(f"Text {i}: {text}")
        print(f"Embedding[:6]: {np.round(emb[:6], 4)}")

    # 归一化后，向量内积即余弦相似度
    similarity_matrix = embeddings @ embeddings.T
    print("\nCosine Similarity Matrix:")
    print(np.round(similarity_matrix, 4))


if __name__ == "__main__":
    main()
