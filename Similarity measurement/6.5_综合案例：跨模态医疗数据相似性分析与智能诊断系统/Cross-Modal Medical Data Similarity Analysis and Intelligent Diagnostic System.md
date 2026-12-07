Cross-Modal Medical Data Similarity Analysis and Intelligent Diagnostic System.py代码核心目标是把**文本、医学影像特征、基因表达特征**映射至同一维度空间进行多模态融合检索，并依据 Top-K 相似历史病例输出加权诊断建议与可解释证据。

---

### 1. 类属性与初始化（`__init__`）

* **共享空间与权重归一化**：`shared_dim` 设定单模态投影后的统一向量维度（默认 `64`）；`modal_weights` 对文本、影像、基因三模态权重做归一化，确保加权拼接比例可控（默认 `0.40 : 0.35 : 0.25`）。
* **特征编码器与投影矩阵占位**：
* `vectorizer` 使用字符级 `char_wb` 的 `1~2` 元语法提取 TF-IDF 特征，无需额外中文分词器即可捕获字词与短语片段。
* `text_proj`、`image_proj`、`gene_proj` 在建库阶段初始化，用于将不同原始维度的特征线性投影到 `shared_dim` 空间。


* **库状态与索引存储**：保存参考病例的 `patient_ids`、`diagnoses`、各模态归一化嵌入、融合嵌入 `fused_embeddings`、基因二值矩阵 `gene_binary`，以及 FAISS 内积索引 `joint_index`。

---

### 2. 核心方法逐段解析

#### ① `_l2_normalize` 与 `_init_projections`：向量归一化与投影初始化

* `_l2_normalize` 按行计算欧氏范数并做除法（分母加 `1e-12` 防止零向量除零），使后续向量内积等价于**余弦相似度**。
* `_init_projections` 用零均值、标准差 $1 / \sqrt{\text{输入维度}}$ 的正态分布初始化投影矩阵，保持投影前后方差处于同一量级。

#### ② `fit_reference_database`：构建历史确诊病例索引

1. 拟合 TF-IDF 并将文本、影像、基因矩阵统一转为 `float32`。
2. 初始化三组投影矩阵，分别计算单模态向量并做 L2 归一化。
3. 将基因表达按 `> 0.5` 阈值转为 `uint8` 二值谱 `gene_binary`，供后续汉明距离核查。
4. 按 `modal_weights` 加权拼接三模态向量并再次归一化，存入 `faiss.IndexFlatIP` 建立精确余弦相似度检索库。

#### ③ `transform_query`：查询样本向量化

* 复用已拟合的 `vectorizer`、`text_proj`、`image_proj`、`gene_proj` 与 `modal_weights`，把新患者的多模态数据变换到与参考库完全一致的共享空间与融合空间，避免数据泄露与维度错位。

#### ④ `diagnose`：跨模态检索、加权投票与可解释证据

* **联合检索与基因距离核查**：用 `joint_index.search` 检索 `top_k` 个最相似历史病例；同时用 `BallTree(..., metric="hamming")` 计算二值基因谱的汉明距离。
* **分模态相似度拆解**：在 `neighbor_indices` 范围内分别计算文本、影像、基因的单模态余弦相似度，方便排查是哪一模态主导了匹配。
* **加权诊断推理**：对每个邻居的诊断标签累加权重 `sim_score + 1e-4`，归一化后得到各候选诊断的相对置信度，并按降序排列输出 `recommended_diagnosis`、`candidates` 与 `similar_cases` 证据明细。

---

### 3. `run_demo()` 演示流程与工程边界

* **模拟两类典型病例库**：`P001~P003` 构造为头痛/恶心/视力模糊文本、正偏移影像特征与前 50 维高表达基因，对应“偏头痛/颅内压评估”；`P004~P006` 构造为发热/咽痛/咳嗽文本、负偏移影像特征与后 50 维高表达基因，对应“急性上呼吸道感染”。
* **查询验证**：对两例新患者执行 `diagnose(top_k=3)`，打印推荐诊断、加权置信度及各近邻的联合相似度、三模态分项相似度和基因汉明距离。
* **原型局限性**：当前投影矩阵为随机初始化，未经过有监督或对比学习训练，因此仅适用于验证**跨模态融合检索与加权推理管线**；生产环境中需替换为领域编码器并加入临床规则校验。

<img width="1069" height="420" alt="d255127f-d0f4-4bb5-9ece-a8ee0abfcd08" src="https://github.com/user-attachments/assets/ba6278ff-4b43-4973-8c42-e7e49ccada6d" />
