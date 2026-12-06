Text and Image Retrieval Using LSH.py代码实现了一个**同时支持文本特征与图像特征的余弦局部敏感哈希（LSH）近似检索原型**，包含三部分：特征提取与归一化、多表随机超平面哈希桶索引（`CosineLSH`），以及文本/图像检索结果输出与精排。

---

### 一、 文本与图像特征提取模块

* **`extract_text_embeddings(documents, n_components, max_features, seed)`**
* 先通过 `TfidfVectorizer` 将文本转为词频-逆文档频率稀疏矩阵，再用 `TruncatedSVD` 做潜在语义降维，最后通过 `normalize(..., norm="l2")` 将每行缩放到单位长度。
* 加入了样本数与特征维数边界保护：`max_valid_dim = min(tfidf_mat.shape[0] - 1, tfidf_mat.shape[1])`，避免 `n_components` 超过可用上限报错；若有效维度小于 1，则直接对稠密 TF-IDF 矩阵做 L2 归一化。


* **`extract_image_embeddings_from_paths(image_paths, resize_shape)`**
* 提供了读取真实图片文件的原型接口：用 `PIL.Image` 打开图像并转为 `RGB`、统一缩放至 `resize_shape`（默认 `(32, 32)`），展平并归一化到 `[0, 1]` 后做 L2 归一化，输出形状 `(N, H*W*3)`。在生产环境中可替换为 CNN、ViT 或 CLIP 等深度视觉编码器的特征输出。


* **`generate_synthetic_image_embeddings(num_images, dimensions, seed)`**
* 用 `np.random.default_rng(seed)` 生成零均值标准正态向量并做 L2 归一化，用于无本地图片时的快速联调与验证。



---

### 二、 `CosineLSH` 多表余弦哈希索引类

#### 1. 初始化与超平面张量（`__init__`）

* 校验 `dimensions > 0`、`1 <= num_hashes <= 62` 与 `num_tables > 0`，防止 `np.int64` 位掩码溢出。
* `self.planes` 形状为 `(num_tables, num_hashes, dimensions)`，为每张哈希表生成独立的一组随机超平面法向量。
* `self.bit_weights = 1 << np.arange(num_hashes, dtype=np.int64)` 用于将 $K$ 个布尔投影位打包为单个整数桶键（比字符串拼接更紧凑、查字典更快）。

#### 2. 批量与单条哈希映射（`_hash_batch` / `_hash_single`）

* 计算向量与随机超平面的内积：`proj = vectors @ self.planes[table_idx].T`（建表批量）或 `self.planes[table_idx] @ vector`（单条查询）。
* `(proj > 0.0).astype(np.int64)` 将投影符号量化为 `0/1` 位，再与 `self.bit_weights` 点积得到整型桶号 `bucket_id`。

#### 3. 建索引与两阶段检索精排（`fit` / `query`）

* **`fit`：** 对输入矩阵做 L2 归一化后存入 `self.vectors`，逐表批量算桶并把样本索引写入 `self.tables[t][b_id]`。
* **`query`（粗筛 + 精排）：**
1. **多表查桶合并：** 将查询向量归一化为 `q_unit`，在 `num_tables` 个表中分别计算桶号并合并命中的候选索引集合（去重）。
2. **空桶回退：** 若多表均未命中候选，当 `fallback_all_if_empty=True` 时退化为全库索引；否则返回 `([], 0)`。
3. **余弦精排：** 因为 `self.vectors` 与 `q_unit` 均为单位向量，直接通过矩阵乘法 `sims = cand_vecs @ q_unit` 即可得到余弦相似度，按降序取前 `top_k` 个 `(索引, 相似度)` 并返回候选集大小。



---

### 三、 检索演示与工程特点

* **`print_retrieval_results` 与 `__main__`：**
* 文本部分用 10 条分类短语演示了第 3 条文本（交通工具）的检索与排序结果。
* 图像部分用 20 条 16 维模拟嵌入演示了“向 `image_vecs[4]` 叠加 `0.08` 噪声并归一化”后的近似检索。


* **实现优势与改进空间：**
* 文本与图像共用同一套 `CosineLSH` 接口，向量归一化后精排直接用点积计算余弦相似度，代码结构清晰。
* `query_vector` 在单条查询时逐表调用 `_hash_single`，若后续需要批量并发查询，可扩展批量查询接口；此外，在图像特征维度较高或数据量增大时，通常需配合更强的视觉表征与参数 `(num_hashes, num_tables)` 调优。
---

### 四、 运行结果
<img width="660" height="325" alt="434bda6e-f9a9-4563-8d6b-a417dbae509e" src="https://github.com/user-attachments/assets/26c0989d-9987-400e-893a-14de12b8268d" />
