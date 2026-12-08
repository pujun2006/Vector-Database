Semantic Vector Embedding Generation.py代码实现了一个完整的**批量文本语义嵌入向量生成与相似度验证流程**，核心链路是：**文本输入 $\rightarrow$ 分词编码 $\rightarrow$ 深度编码器推理 $\rightarrow$ 掩码均值池化 $\rightarrow$ L2 归一化 $\rightarrow$ 余弦相似度计算**。

---

### 1. 运行设备与模型加载

* **`get_device()`**：按优先级检测计算硬件（`cuda` $\rightarrow$ `mps` $\rightarrow$ `cpu`），确保显卡加速可用时自动使用 GPU，否则回退到 CPU。
* **`load_model_and_tokenizer(model_name)`**：
* 使用 Hugging Face 的 `AutoTokenizer` 和 `AutoModel` 加载分词器与骨干网络，并将模型迁移至目标 `device`。
* 默认采用 `BAAI/bge-small-en-v1.5` 这类面向句向量/语义检索优化的模型，输出维度由 `model.config.hidden_size` 决定（通常为 384 或 768 维）。
* 调用 `model.eval()` 关闭 Dropout 等训练期随机层，保证推理结果确定且稳定。



---

### 2. 掩码均值池化（`mean_pooling`）

Transformer 的 `last_hidden_state` 形状为 `(batch_size, seq_len, hidden_size)`，为每个词元（token）输出一个向量。要得到整句向量，需要对有效词元求平均：

1. **`input_mask_expanded`**：将二维 `attention_mask`（有效词元为 `1`，填充 `[PAD]` 为 `0`）扩展到与 `last_hidden_state` 相同的三维形状。
2. **`sum_embeddings`**：将隐藏状态与掩码相乘后沿词元维度 `dim=1` 求和，使 `[PAD]` 位置的数值归零，不参与累加。
3. **`sum_mask` 与除法**：统计每条文本的实际有效词元数，并用 `torch.clamp(..., min=1e-9)` 防止除零错误，最后得到句向量。

---

### 3. 批量推理与归一化（`generate_embeddings`）

* **空输入保护**：当 `texts` 为空列表时，直接返回形状为 `(0, hidden_size)` 的 `float32` 空数组，避免后续拼接报错。
* **分批推理与显存管理**：
* 外层循环按 `batch_size` 切片，避免一次性塞入过多长文本导致显存/内存溢出（OOM）。
* `with torch.no_grad():` 禁用梯度计算，减少显存占用并加快前向传播。
* `tokenizer(..., padding=True, truncation=True, max_length=max_length, return_tensors="pt")` 将同一批次文本对齐到批次内最大长度（不超过 `max_length`），超长则截断。


* **L2 归一化（`F.normalize(..., p=2, dim=1)`）**：将每个句向量的模长缩放到 `1`。归一化后，向量空间中的内积（点积）就等价于余弦相似度，便于后续做语义检索或聚类。
* **回传与拼接**：通过 `.cpu().numpy()` 将张量转回主机内存的 NumPy 数组，再用 `np.vstack` 合并所有批次结果。

---

### 4. 主流程与相似度矩阵（`main`）

* **示例文本设计**：前两句表达相近的“语义/向量检索”含义，第三句是无关的“烘焙步骤”，用于检验表征是否具备语义区分能力。
* **余弦相似度矩阵（`embeddings @ embeddings.T`）**：当向量已做 L2 归一化时，矩阵乘法 `E @ E.T` 可一次性算出所有句子两两之间的余弦相似度（取值通常在 `-1` 到 `1` 之间，越接近 `1` 表示语义越相近）。输出矩阵的对角线恒为 `1.0`（自身与自身的相似度）。
---
### 5. 运行结果
<img width="915" height="321" alt="8a1c1fe0-5ac4-400d-b0ec-8738cfd11ecb" src="https://github.com/user-attachments/assets/0c50236a-dce7-4575-984f-0bafdf3b3939" />
