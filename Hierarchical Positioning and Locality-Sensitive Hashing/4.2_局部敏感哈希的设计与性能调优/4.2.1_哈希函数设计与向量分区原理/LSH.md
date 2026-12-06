LSH.py代码实现了一个基于随机超平面投影 + 多哈希表（Multi-Table LSH）的余弦相似度近似最近邻检索原型，包含数据生成、批量哈希建索引、多表候选取并集以及精确精排四个阶段。

---

### 1. 工具函数解析

* **`generate_vectors(num_vectors, dimensions, seed)`**
使用 `np.random.default_rng(seed)` 生成形状为 `(num_vectors, dimensions)` 的标准正态分布矩阵（均值 0、方差 1）。相比均匀分布 `[0, 1)`，零均值分布使向量均匀散布在原点周围，避免全部集中于单一象限而扭曲夹角分布。
* **`cosine_similarity_batch(query, candidates)`**
计算单个查询向量 `query` 与候选向量矩阵 `candidates`（形状 `(M, D)`）的余弦相似度：

$$\text{sim}(\mathbf{q}, \mathbf{c}_i) = \frac{\mathbf{q} \cdot \mathbf{c}_i}{\Vert{}\mathbf{q}\Vert{}_2 \cdot \Vert{}\mathbf{c}_i\Vert{}_2}$$



分母通过 `np.maximum(..., 1e-12)` 防止零向量引发除零错误。

---

### 2. `MultiTableCosineLSH` 核心机制

#### 初始化（`__init__`）

* 参数校验：`num_hashes` 限制在 `1..62` 之间，确保 `np.int64` 位掩码不会溢出符号位；`num_tables` 必须大于 0。
* 随机超平面张量：`self.tables_planes` 形状为 `(num_tables, num_hashes, dimensions)`（记为 $(L, K, D)$）。每个哈希表各自拥有一组独立的 $K$ 个 $D$ 维随机法向量。
* 位权重向量：`self.bit_weights = 1 << np.arange(num_hashes, dtype=np.int64)`，对应 $[1, 2, 4, \dots, 2^{K-1}]$，用于把 $K$ 个 `0/1` 比特压缩为一个整数桶键。
* 桶结构：`self.hash_tables` 是长度为 $L$ 的列表，每个元素是一个 `dict[int, list[int]]`，键为整数桶 ID，值为落入该桶的原向量索引列表。

#### 哈希映射（`_batch_hash_table` 与 `_single_hash_table`）

* **投影与符号量化：** `vectors @ planes.T` 得到投影值；`(projections > 0.0).astype(np.int64)` 将正投影映射为 `1`、非正投影映射为 `0`。这等价于判断向量位于随机超平面的哪一侧。
* **整数打包：** `bits @ self.bit_weights` 通过点积完成加权求和，将 $K$-bit 二进制码转换为单个整数 `bucket_id`，作为字典键比拼接字符串更紧凑、查找更快。

#### 建索引（`fit`）

* 将输入转为 `np.float64` 并检查二维形状 `(N, D)`。
* 保留 `self.data_vectors` 引用以便后续做精确距离精排。
* 对每个表 `t` 批量算出所有向量的桶号，再遍历写入 `self.hash_tables[t]`。

#### 查询与精排（`query`）

1. **多表查桶与合并（“或”逻辑）：** 遍历 $L$ 个哈希表，分别计算查询向量在该表的 `bucket_id`，取出对应桶内索引并加入 `candidate_set`（自动去重）。只要在任意一个表中同桶碰撞，就会进入候选池。
2. **空桶回退：** 若所有表均未命中任何候选向量，当 `fallback_all_if_empty=True` 时退化为全量索引检索，保证有结果返回；否则返回空列表。
3. **局部精排：** 取出 `candidate_vecs = self.data_vectors[candidate_indices]`，计算精确余弦相似度，`np.argsort(-scores)[:top_k]` 按降序取前 `top_k` 个结果，并转回原始全局索引与浮点相似度分值。

---

### 3. 主流程演示与工程特征

* `__main__` 中构造了 `2000` 条 `64` 维向量与 `8` 表 × `8` 哈希位的 LSH 索引，以 `vectors[0]` 加微小噪声作为查询向量，同时打印 LSH 结果与全量精确 Top-5 用于对照。
* **当前实现的工程取舍：**
* **优点：** 矩阵化投影清晰、无字符串拼接开销、多表合并提升召回且带精确重排。
* **待扩展点：** `data_vectors` 需完整驻留内存用于精排；当前未实现多探针（翻转比特探测相邻桶）与动态增量插入/删除；在超大规模场景下，若需更高检索吞吐或更低内存，通常会进一步结合量化或图索引对比评估。
---
### 4. 运行结果
<img width="1044" height="60" alt="ab559d3d-abae-4a8b-8ab1-a95fa6545408" src="https://github.com/user-attachments/assets/bc4e8f7e-cc83-408b-bee4-e501d08e7eae" />
