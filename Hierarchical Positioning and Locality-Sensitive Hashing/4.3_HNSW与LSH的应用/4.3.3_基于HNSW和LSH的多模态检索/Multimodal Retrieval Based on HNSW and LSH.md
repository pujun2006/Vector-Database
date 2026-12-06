Multimodal Retrieval Based on HNSW and LSH.py代码实现了一个“对齐特征空间 + LSH 多表分桶粗筛 + HNSW 分层图子集精搜”的混合多模态检索原型，覆盖了文本查文本、图像查图像以及跨模态（文本查图像）三种检索模式。

---

### 一、 数据结构与空间对齐模块

* **`MultimodalItem` 数据类：** 记录 `item_id`、`modality`（`"text"` 或 `"image"`）与 `label`（文本内容或图像标识），将不同模态条目统一纳入同一索引编号体系。
* **`cosine_distance(a, b)`：** 计算 `1.0 - sim`（裁剪至 `[0.0, 2.0]`），零范数向量安全返回 `1.0`，保证余弦距离越小表示方向越相近。
* **`build_aligned_multimodal_data`：**
* 文本侧先经 `TfidfVectorizer` 与受样本上限约束的 `TruncatedSVD` 降维，再通过随机投影矩阵映射到 `shared_dim` 维并做 L2 归一化。
* 图像侧生成零均值正态向量并做 L2 归一化（真实工程中可将这一步替换为 CLIP、SigLIP 等多模态编码器的对齐特征）。
* 最终按顺序拼接为 `all_vecs`（前段为文本、后段为图像），并生成对应的 `items` 列表。



---

### 二、 `CosineLSH` 分桶粗筛类

* **初始化与编码（`__init__` / `_hash_single`）：** 为 `num_tables` 个哈希表各自生成 `(num_hashes, dimensions)` 的随机超平面，利用 `1 << np.arange(num_hashes)` 位权重将二值投影符号打包为整型桶键。
* **建桶与候选过滤（`fit` / `query_candidates`）：** `fit` 对输入做 L2 归一化并批量填入各表桶映射；`query_candidates` 合并查询向量在各表命中桶的索引，并支持通过 `allowed_indices` 预先限定目标模态或子集范围。

---

### 三、 `CosineHNSW` 分层图精搜类

* **指数分层与双向连边（`_sample_level`、`build`、`_connect_bidirectionally`）：** 按指数衰减分布采样节点最高层级，从最高层贪心下沉后在对应层建立双向邻居连接，并在邻居数超过 `m` 时按余弦距离裁剪保留最近的 `m` 条边。
* **带候选集约束的层内搜索（`_search_layer` / `search_top_k`）：**
* 搜索时使用最小堆 `candidates` 推进图遍历、最大堆 `results`（存负距离）维护宽度为 `ef` 的较优候选，并结合 `visited` 避免重复访问。
* 当传入 `allowed_set` 时，图遍历仍可在全图中寻路靠近查询区域，但仅将 `allowed_set` 中的节点纳入 `results` 候选结果，从而在保证图连通性的同时筛选出符合条件的目标条目。



---

### 四、 混合检索器与主流程（`HybridMultimodalRetriever`）

* **`retrieve` 执行链路：**
1. 若指定 `target_modality`（如 `"text"` 或 `"image"`），先构造该模态的 `allowed_indices`。
2. 调用 `lsh.query_candidates` 获取多表分桶命中的候选索引；若命中为空且 `fallback_if_lsh_empty=True`，则退化为模态允许集（或全集）。
3. 将候选集合传入 `hnsw.search_top_k`，在分层图中完成局部近邻精搜并将距离还原为余弦相似度返回。


* **`__main__` 三类演示：** 依次演示了**文本查文本**、**图像查图像**以及**文本向量查图像模态（跨模态检索）**，并打印有效候选规模与 `Top-5` 排序结果。

---

### 五、 运行结果
<img width="726" height="508" alt="fa044fc2-3f87-4d02-989e-51fba285041b" src="https://github.com/user-attachments/assets/05bdee0c-2df7-4468-a02b-c28885e41148" />

---
### 六、 实现特点与局限

* **优势：** 真正把 LSH 的多表分桶与 HNSW 的分层图搜索串联起来，且让 HNSW 参与了带候选集合约束的精搜，而非仅做暴力余弦计算。
* **局限：** `build_aligned_multimodal_data` 中的随机线性投影只是为了在无预训练多模态权重时统一维度，并不能学出真实的跨模态语义对齐；此外，纯 Python 节点级循环在数据量增大时会有明显耗时，且在小规模数据上“LSH 粗筛 + HNSW 精搜”有时会比单独使用 HNSW 损失少量召回，适合作为两级检索架构原型进一步调参对比。
