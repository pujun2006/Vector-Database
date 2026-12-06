Analysis of Memory Usage and Computational Performance of LSH.py这段代码实现了一个**集成了内存分层估算、近似召回评估、候选集过滤率统计与延迟基准测试的多表余弦局部敏感哈希（LSH）评测脚本**，用于定量分析 `(K, L)` 参数对内存占用、建索引耗时、查询耗时与召回精度的影响。

---

### 一、 数据生成与相似度计算模块

* **`generate_vectors(num_vectors, dimensions, seed)`**
使用 `np.random.default_rng(seed)` 生成 `(N, D)` 标准正态分布矩阵。零均值分布让向量均匀分布在原点周围，避免 `[0, 1)` 均匀分布将所有点挤在第一象限而扭曲向量夹角分布。
* **`cosine_similarities(query, matrix)`**
批量计算单个查询向量 `query` 与候选向量矩阵 `matrix` 的余弦相似度：

$$\text{sim}(\mathbf{q}, \mathbf{c}_i) = \frac{\mathbf{q} \cdot \mathbf{c}_i}{\Vert{}\mathbf{q}\Vert{}_2 \cdot \Vert{}\mathbf{c}_i\Vert{}_2}$$



通过 `np.maximum(..., 1e-12)` 防止分母为零。

---

### 二、 `BenchmarkedCosineLSH` 核心类解析

#### 1. 初始化与超平面参数（`__init__`）

* 参数校验：`num_hashes`（$K$）限制在 `1..62` 之间，确保 `np.int64` 位掩码不会溢出；`num_tables`（$L$）必须大于 0。
* **随机超平面张量：** `self.hash_planes` 形状为 `(L, K, D)`，每个哈希表独立维护 $K$ 个 $D$ 维随机法向量。
* **位权重与哈希表：** `self.bit_weights = 1 << np.arange(K, dtype=np.int64)` 将 $K$ 个布尔位编码为单个整数桶键；`self.tables` 为长度为 $L$ 的字典列表，保存 `bucket_id -> [向量索引]`。

#### 2. 批量与单条哈希映射（`_hash_batch` / `_hash_single`）

* **批量投影与符号量化：** `vectors @ planes.T` 得到 `(N, K)` 投影矩阵，`(projections > 0.0).astype(np.int64)` 将正投影映射为 `1`、其余为 `0`，再通过 `bits @ self.bit_weights` 生成整型桶号。
* **单条查询哈希：** 对单个查询向量计算 `planes @ vector` 并打包成 `int` 桶键，便于在各表中直接查字典。

#### 3. 建索引、候选合并与 Top-K 精排（`insert` / `query_candidates` / `query_top_k`）

* **`insert`：** 校验输入二维形状 `(N, D)`，缓存原始矩阵 `self.vectors` 用于精排，逐表批量算桶并写入 `self.tables`。
* **`query_candidates`：** 遍历 $L$ 个表，将查询向量命中的桶内索引合并到 `set` 中去重（实现多表“或”逻辑，提升边界近邻召回）。
* **`query_top_k`：** 取出候选向量计算精确余弦相似度，按降序取前 `top_k` 个 `(原始索引, 相似度)` 并返回候选集大小；当候选为空且 `fallback_if_empty=True` 时退化为全库检索。

#### 4. 内存明细估算（`estimate_memory_breakdown`）

将内存拆分为三块（单位为字节）：

* **`planes_bytes`：** 超平面矩阵与位权重数组的 `nbytes`。
* **`buckets_bytes`：** 外层列表、各层 `dict` 表头、整数桶键对象大小，以及每个索引列表对象头加上 `len(indices) * sys.getsizeof(0)` 的引用槽位估算。
* **`raw_vectors_bytes`：** 精排所需原始向量矩阵的 `nbytes`（可通过 `include_raw_vectors` 控制是否纳入总计）。

---

### 三、 基准测试流程（`run_benchmark`）

1. **构建数据集与扰动查询集：** 生成 `5000` 条 `64` 维向量；随机抽取 `100` 条向量叠加 `0.1` 倍标准正态噪声作为查询集，模拟带噪声近邻检索。
2. **全量精确基线：** 先用 `time.perf_counter()` 测量全量暴力检索的平均单次耗时，并记录每条查询的真实 `Top-K` 索引集合。
3. **多组 `(K, L)` 参数对比：** 默认测试 `[(6, 4), (8, 6), (10, 10)]`，逐项统计：
* **`Build(ms)`：** 建桶总耗时。
* **`Query(ms)`：** 单次查询平均耗时（含查桶、去重与候选精排）。
* **`Recall@K`：** LSH 返回 `Top-K` 与全量精确 `Top-K` 的平均重合比例。
* **`CandRatio`：** 平均候选集大小占全量向量的比例（衡量过滤力度与精排负担）。
* **`IdxMem(KB)`：** 仅计入投影矩阵与哈希桶结构的索引内存占用。



---

### 四、 运行结果
<img width="760" height="201" alt="43321ab6-e900-4e48-a071-4b613d831add" src="https://github.com/user-attachments/assets/1e79dd20-9eb3-4a6e-b20e-24c05b5ecc32" />

---
### 五、 代码实现中的关键权衡

* **优点：** 矩阵化投影减少了 Python 层逐维循环，桶键用整数替代字符串提升了查表效率，且把“索引内存”与“精排原始向量内存”分开统计，便于定位瓶颈。
* **可进一步扩展的点：** `query_candidates` 最终转为 `list(candidates)` 时未排序，跨多次查询的集合遍历顺序不固定；若数据量继续增大或需要更高召回，可进一步加入多探针（翻转单比特探测相邻桶）或与 IVF / HNSW 等索引做对比评测。
