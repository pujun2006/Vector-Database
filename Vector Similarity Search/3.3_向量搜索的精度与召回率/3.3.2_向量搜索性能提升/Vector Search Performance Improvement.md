Vector Search Performance Improvement.py代码构建了一个完整的**向量搜索性能优化对比基准（Benchmark）**，围绕**聚类结构数据生成**、**精确暴力基线**、**分块多线程暴力检索**以及简化版 IVF + INT8 标量量化 + 原始向量重排（`SimpleIVFQuantizedIndex`）展开，最终对比不同方法在 **耗时**、**QPS** 与 **Recall@K** 上的表现。

---

## 一、 核心模块拆解

### 1. 聚类数据生成：`generate_clustered_vectors`

该函数生成带有簇结构的模拟向量库与查询集，更贴近真实语义向量在向量空间中成团分布的特征：

* **簇中心与局部噪声**：先生成 `num_clusters`（默认 `32`）个 `float32` 簇中心（放大 `3.0` 倍拉大簇间距），再通过 `db_cluster_ids` 与 `q_cluster_ids` 为数据库和查询向量分配所属簇并叠加方差因子 `0.6` 的正态噪声。
* **作用**：相比纯均匀或无簇结构的随机向量，聚类分布能让基于簇划分的检索策略更自然地体现空间剪枝效果。

---

### 2. 精确暴力检索基线：`exact_topk_brute_force`

该函数计算全量平方欧氏距离并取 Top-$K$，作为**耗时基准**与 **Recall@K 真值**来源：

* **矩阵展开计算平方距离**：利用 $\Vert{}q - x\Vert{}^2 = \Vert{}q\Vert{}^2 + \Vert{}x\Vert{}^2 - 2 q \cdot x$（`q_sq + db_sq - 2.0 * (queries @ database.T)`），并用 `np.maximum(..., 0.0)` 防止浮点误差产生微小负数；排序上平方欧氏距离与欧氏距离严格单调等价，省去开方开销。
* **高效 Top-$K$ 截取**：先用 `np.argpartition` 找出前 `k_eff` 个无序候选，再对这 `k_eff` 个值做 `np.argsort` 得到严格升序排名。

---

### 3. 分块 + 线程池暴力检索：`parallel_block_topk`

该函数将数据库按 `block_size` 切片后交由 `ThreadPoolExecutor` 并行计算块内局部 Top-$K$，最后合并各块结果并全局重排：

* **完整覆盖尾部数据**：使用 `range(0, n_db, block_size)` 切分，最后一块自动截断到 `min(start + block_size, n_db)`，修复了整除丢弃尾数的问题。
* **定位对照角色**：每个块仍对块内全部向量算距离，属于**无剪枝并行化**，用来对比线程调度开销以及与真正索引剪枝的差距。

---

### 4. IVF + INT8 量化 + 精排索引：`SimpleIVFQuantizedIndex`

这是整段代码的核心优化实现，分 `fit`（建索引与量化）和 `search`（两阶段检索与重排）两部分：

* **训练阶段（`fit`）**：
1. **轻量 k-means 建倒排桶**：迭代 `n_iters` 轮更新 `nlist` 个质心，若某簇为空则随机挑取数据库向量重新初始化；最终将各向量归入最近质心对应的 `inverted_lists[c]`。
2. **INT8 标量量化**：记录全局 `min_val` 与量化步长 `scale = (max_val - min_val) / 255.0`，将 `float32` 线性映射到 `[0, 255]` 的 `uint8` 数组 `db_int8`，体积降至约原来的 1/4。


* **检索阶段（`search`）**：
1. **粗筛簇探测（`nprobe`）**：计算查询向量到各质心的距离，仅选取最近的 `nprobe` 个簇，合并对应倒排桶中的候选向量 ID（`np.unique` 去重），跳过其余簇。
2. **INT8 近似距离初筛**：将查询向量按同一 `scale` 与 `min_val` 量化后，在候选集上计算 `uint8` 转 `int32` 的平方差近似距离，快速挑出 `cand_budget = max(top_k * rerank_factor, top_k)` 个候选。
3. **原始向量精排**：用 `db_original` 对这批少量候选重新计算精确平方距离并排序，输出最终 `top_k` 结果，缓解量化误差带来的排序偏差。



---

## 二、 评测与主程序逻辑

* **召回率与基准测时（`recall_at_k` 与 `benchmark_method`）**：`recall_at_k` 逐条计算预测 Top-$K$ 与精确暴力 Top-$K$ 的交集占比并取均值；`benchmark_method` 先执行一次预热调用减少冷启动干扰，再用 `time.perf_counter()` 统计总耗时与 `QPS = num_queries / elapsed`。
* **主流程对比**：在 `20,000 × 128` 数据与 `200` 条查询下，依次对比：
1. 精确暴力检索（Baseline）
2. 分块 + 多线程暴力检索（无剪枝）
3. `IVF(nprobe=2) + INT8 + 精排`（更激进剪枝，速度更快、召回相对较低）
4. `IVF(nprobe=8) + INT8 + 精排`（探测更多簇，召回更高、耗时相应增加）



---

## 三、 运行结果
<img width="995" height="166" alt="a2d93bab-0fa6-4bce-949f-04bcc025dba9" src="https://github.com/user-attachments/assets/c53aa262-f492-4ad6-9f8a-3c5e1dd26677" />

---
## 四、 可留意的细节与扩展点

* **簇内候选数量不均**：k-means 划分出的簇大小可能不均衡，部分查询探测到的候选总数可能少于 `cand_budget` 或 `top_k`，代码中已用 `min(..., len(...))` 做越界保护。
* **距离度量一致性**：`SimpleIVFQuantizedIndex` 内部使用平方欧氏距离做聚类分配、粗筛与精排，与 `exact_topk_brute_force` 的度量口径保持一致；若切换到余弦相似度，需先对向量做 L2 归一化或改用内积/余弦度量。
