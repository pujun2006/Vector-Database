LSH Bucketing Mechanism.py代码实现了一个**可调参的多表余弦局部敏感哈希（LSH）原型与评测框架**，将“随机超平面分桶”“多表候选合并”“精确余弦相似度精排”以及“桶分布与 `(K, L)` 参数网格对比”串联成完整流程。

---

### 一、 基础辅助函数

* **`generate_vectors(num_vectors, dimensions, seed)`**
使用 `np.random.default_rng(seed)` 生成 `(num_vectors, dimensions)` 的标准正态分布矩阵。零均值分布让向量在各方向均匀扩散，避免均匀分布 `[0, 1)` 将数据全部挤在第一象限而导致夹角分布失真。
* **`cosine_similarities(query, matrix)`**
批量计算单个 `query` 向量与候选向量矩阵 `matrix` 的余弦相似度：

$$\text{sim}(\mathbf{q}, \mathbf{c}_i) = \frac{\mathbf{q} \cdot \mathbf{c}_i}{\Vert{}\mathbf{q}\Vert{}_2 \cdot \Vert{}\mathbf{c}_i\Vert{}_2}$$



通过 `np.maximum(..., 1e-12)` 避免零向量导致除零错误。

---

### 二、 `TunableCosineLSH` 核心类设计

#### 1. 初始化与状态结构（`__init__`）

* 参数校验：`num_hashes`（记为 $K$）限制在 `1..62` 之间，确保 `np.int64` 位掩码不会溢出符号位；`num_tables`（记为 $L$）必须为正整数。
* 随机超平面张量：`self.hash_planes` 形状为 `(L, K, D)`，每个哈希表各自独立生成 $K$ 个 $D$ 维随机法向量。
* 位权重与桶映射：`self.bit_weights = 1 << np.arange(K, dtype=np.int64)` 将 $K$ 个 `0/1` 位打包为单个整数桶键（比字符串拼接更紧凑、查找更快）；`self.tables` 为长度为 $L$ 的字典列表，存储 `bucket_id -> [向量索引列表]`。

#### 2. 批量与单条哈希映射（`_hash_batch` / `_hash_single`）

* 向量与超平面矩阵做点积 `vectors @ planes.T` 得到投影值；`(projections > 0.0).astype(np.int64)` 将正投影映射为 `1`、非正投影映射为 `0`，等价于判断向量位于哪个超平面半空间。
* `bits @ self.bit_weights` 把二值向量转化为整型桶号，供建索引和查询共用同一套编码规则。

#### 3. 建桶、候选检索与 Top-K 精排（`insert` / `query_candidates` / `query_top_k`）

* **`insert`：** 校验输入二维形状 `(N, D)`，保存原始矩阵 `self.vectors` 供后续精排，并逐表批量计算桶号后写入 `self.tables`。
* **`query_candidates`：** 在 $L$ 个哈希表中分别计算查询向量的桶键，合并所有命中桶的索引并去重（实现多表“或”逻辑，提升边界近邻召回）。
* **`query_top_k`：** 取出候选向量计算精确余弦相似度，`np.argsort(-sims)[:top_k]` 取降序前 `top_k` 项；当候选为空且 `fallback_if_empty=True` 时退化为全库检索，保证结果可用性。

#### 4. 桶分布诊断（`bucket_stats`）

* 逐表统计桶数量 `num_buckets`、最大桶容量 `max_bucket_size`、平均桶容量 `mean_bucket_size` 与 95 分位数 `p95_bucket_size`，用于判断桶划分是否过细（大量空桶/单元素桶）或过粗（少数大桶聚集过多候选项，拖慢精排）。

---

### 三、 参数调优评测与主流程

* **`evaluate_tuning`：** 先计算每条查询向量的全量精确 `Top-K` 集合作为基准，再遍历 `param_grid` 中的 `(K, L)` 组合，统计平均 **Recall@K**、平均候选集占比 **CandRatio**（候选数 / 总向量数）与单次查询平均耗时 **Query(ms)**。
* **`__main__` 执行逻辑：**
1. 生成 `2000` 条 `32` 维向量，以 `K=6, L=5` 构建索引并打印各表桶分布统计。
2. 基于前 `30` 条向量叠加高斯噪声构造测试查询集，演示单条查询的候选集规模与 Top-5 结果。
3. 对比 `[(4, 3), (6, 5), (8, 8), (10, 12)]` 四组参数，直观展示“增大 `K` 增强过滤、增大 `L` 提升召回、候选集与耗时随之变化”的权衡关系。
---
### 四、 运行结果
<img width="1181" height="450" alt="29b33590-ad55-45c9-ad42-d5d0704eff27" src="https://github.com/user-attachments/assets/593716c3-01fb-44d9-90ce-27ead2895682" />
