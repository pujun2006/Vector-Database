代码实现了一个**基于 `bert-base-chinese` 的中文长文本滑窗切分、动态向量提取与跨段语义相似度计算流水线**。整体结构清晰，兼顾了 GPU/CPU 自适应推理、中文分词空格清洗以及滑窗重叠导致的伪高相似过滤。

---

### 一、 核心流程与模块拆解

#### 1. 模型与推理环境初始化（`load_embedding_model`）

* 自动检测 `cuda` 与 `cpu` 设备。
* **精度策略**：在 GPU 上使用 `torch.float16` 降低显存占用并提升吞吐；在 CPU 上回退到 `torch.float32`，避免部分 CPU 算子对半精度的兼容或性能问题。
* 调用 `model.eval()` 关闭 Dropout 等训练态行为，保证推理确定性。

#### 2. 中文反分词清洗与重叠滑窗切分（`detokenize_chinese` & `split_text_sliding_window`）

* **为什么需要 `detokenize_chinese`？**
`BertTokenizer.decode` 解码中文时，常在单字或标点之间插入空格（例如把 `"求学"` 变成 `"求 学"`）。若直接拿带空格的文本再去二次 `encode`，可能破坏原有分词边界或改变 token 长度。该函数通过正则去掉中日韩字符及全角标点间的多余空格，同时合并连续空白，保留英文单词间的正常空格。
* **滑窗参数约束**：
BERT 单次输入需为 `[CLS]` 和 `[SEP]` 预留 2 个位置，因此有效内容窗口为 `content_window = max_tokens - 2`（默认 `64 - 2 = 62`）。
步长 `step = content_window - overlap`（默认 `62 - 12 = 50`），并通过校验 `0 <= overlap < max_tokens - 2` 防止死循环或步长非正。
* **片段元数据**：每个片段记录 `chunk_id`、`start_token`、`end_token`、`token_count` 和清洗后的 `text`，方便后续溯源定位原文位置。

#### 3. 带 Mask 的均值池化与批量向量化（`masked_mean_pooling` & `generate_batch_embeddings`）

* **均值池化（Mean Pooling）**：
将 `last_hidden_state` 乘以扩展后的 `attention_mask`，把 `[PAD]` 位置的表征置零；求有效 Token 向量之和后除以有效 Token 数（`sum_mask` 用 `clamp(min=1e-9)` 防止除零）。
* **L2 归一化**：
先转回 `float32` 再做 `F.normalize(..., p=2, dim=1)`，一方面避免 `float16` 归一化时的精度溢出/下溢，另一方面让所有句向量落在单位超球面上——此后**向量点积即等于余弦相似度**。
* **批量推理**：使用 `torch.inference_mode()` 禁用梯度计算与自动求导记录，按 `batch_size` 分批 `padding` 与编码，最后 `np.vstack` 拼接成 `[num_chunks, hidden_size]` 的二维矩阵。

#### 4. 跨段相似度计算（`compute_cross_segment_similarity`）

* `embeddings @ embeddings.T` 一次性计算全量两两余弦相似度矩阵，并用 `np.clip(..., -1.0, 1.0)` 消除浮点舍入误差导致的略超 `±1.0` 的值。
* **排除相邻窗口（`abs(i - j) <= 1`）**：
相邻滑窗存在 `overlap` 个重叠 Token，上下文高度重合，相似度天然偏高。过滤相邻片段后，更容易发现**远距离段落之间的主题呼应或情感关联**（例如开头“离家欢喜”与后文“回乡悲哀/沧桑”的对照）。

---

### 二、 运行结果
<img width="1350" height="375" alt="19981546-e52f-4bf6-aaaa-6299064798d0" src="https://github.com/user-attachments/assets/9b979e2d-b88f-418b-bedd-f208fe836f99" />
<img width="770" height="450" alt="30993e71-bbb4-4ea3-95d2-9ca3529cfb94" src="https://github.com/user-attachments/assets/97997747-0f6c-4fd0-80a5-158325311f3c" />


---
### 三、 潜在局限与工程改进建议

1. **原生 BERT 句向量的语义区分度有限**
`bert-base-chinese` 未经过句对对比学习（如 SimCSE、SBERT 或专用中文 Embedding 模型）微调，其均值池化向量的余弦相似度普遍偏高、区分度较平缓（“各向同性”现象）。若用于生产级检索或聚类，建议替换为专用句向量模型（如 `BAAI/bge-base-zh-v1.5` 或 `text2vec` 系列）。
2. **`[CLS]` 与 `[SEP]` 的池化处理**
当前 `masked_mean_pooling` 使用的是整个 `attention_mask`（包含 `[CLS]` 和 `[SEP]`）。多数池化实现会仅对非特殊 Token 做均值池化，在短片段上差异不大，但严格语义表征通常会排除首尾特殊符号。
3. **切片边界截断语义**
纯按 Token 固定步长切分可能在句中或词中切断语义；若对句子完整性敏感，可先按标点/句子分句，再在句粒度上进行滑窗合并。
4. **首尾片段重叠长度不一致**
当总 Token 数不能整除步长时，最后一个片段会提前到达 `end >= len(token_ids)` 并结束，其有效长度可能短于 `max_tokens - 2`，这在 `masked_mean_pooling` 中已被正确处理（按各自实际有效 Token 数平均）。
