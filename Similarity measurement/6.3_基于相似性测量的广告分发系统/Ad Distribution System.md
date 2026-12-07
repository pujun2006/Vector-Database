Ad Distribution System.py代码实现了一个**向量化广告召回（Top-K 相似向量检索）原型与性能对比基准**，分别对比了基于 CPU 空间划分树（`KDTree` / `BallTree`）和基于 GPU 密集矩阵乘法（`CuPy`）的检索方案。

---

### 一、 核心数学原理：L2 归一化与余弦相似度

在向量检索与广告推荐中，常用**余弦相似度**衡量用户向量 $\mathbf{u}$ 与广告向量 $\mathbf{v}$ 的方向一致性：

$$\cos(\theta) = \frac{\mathbf{u} \cdot \mathbf{v}}{\Vert{}\mathbf{u}\Vert{}_2 \Vert{}\mathbf{v}\Vert{}_2}$$

当所有向量先做 **L2 归一化**（即模长 $\Vert{}\mathbf{x}\Vert{}_2 = 1$）：

1. **点积等价于余弦相似度**：<img width="156" height="40" alt="cb826b2b-cc36-4f07-967e-9d775694d84b" src="https://github.com/user-attachments/assets/0bbf6121-8a49-4e4e-9ca2-de812bf865f6" />，数值越大越相似。
2. **欧氏距离与余弦相似度单调相关**：

$$\Vert{}\hat{\mathbf{u}} - \hat{\mathbf{v}}\Vert{}_2^2 = \Vert{}\hat{\mathbf{u}}\Vert{}_2^2 + \Vert{}\hat{\mathbf{v}}\Vert{}_2^2 - 2(\hat{\mathbf{u}} \cdot \hat{\mathbf{v}}) = 2 - 2\cos(\theta)$$



因此，在单位球面上找欧氏距离最近的 $K$ 个点，与找余弦相似度最高的 $K$ 个点在理论上结果一致（浮点误差下可能存在极个别边界差异）。

---

### 二、 模块逐一解析

#### 1. 数据管理模块

* **`generate_user_and_ad_data`**：使用 `np.random.default_rng(seed)` 生成 `float32` 类型的随机用户矩阵 `(user_count, dimensions)` 和广告矩阵 `(ad_count, dimensions)`。相比 `float64`，`float32` 体积减半、计算更快，是推荐与向量检索场景的常见精度选择。
* **`normalize_rows`**：按行计算 L2 范数并做除法；通过 `np.maximum(norms, eps)`（默认 `eps=1e-12`）防止零向量导致除零错误。

#### 2. CPU 检索模块（`search_by_tree`）

* 使用 `scikit-learn` 的 `KDTree`（按坐标轴超平面划分空间）或 `BallTree`（按超球面划分空间），以 `euclidean` 距离建树并批量调用 `tree.query(users_norm, k=k)`。
* **局限性**：空间划分树在低维（如 $d \le 20$）表现较好；当维度升至 `128` 维时，高维空间会出现**维度灾难**，回溯搜索剪枝效率大幅下降，往往退化为接近暴力扫描的开销。
* **返回格式**：字典 `{f"User {i + 1}": indices[i]}`，值为广告索引数组。

#### 3. GPU 批量加速模块（`GPUAdMatcher`）

* **常驻显存与内存连续布局**：`__init__` 将 `ads_norm` 传至 GPU，并生成转置矩阵 `self.ads_T_gpu`（形状 `(dimensions, ad_count)`），配合 `cp.ascontiguousarray` 保证内存连续，提升 `cp.matmul`（底层调用 cuBLAS）访存与计算效率。
* **`warmup`**：首次执行 CUDA 核函数会有上下文初始化或 JIT/算子缓存开销，先用 dummy 数据跑一遍并 `cp.cuda.Stream.null.synchronize()` 同步，可避免首次调用干扰计时。
* **`_topk_from_users_gpu`（两阶段 Top-K）**：
1. `sim_matrix = cp.matmul(users_norm_gpu, self.ads_T_gpu)` 得到 `(batch_users, ad_count)` 相似度矩阵。
2. 先用 `cp.argpartition(-sim_matrix, kth=k_eff - 1, axis=1)[:, :k_eff]` 做部分选择（无需对全部 `100,000` 个广告全排序），再取出这 `k_eff` 个分数做 `cp.argsort` 精确降序排列，最后映射回原始广告索引。


* **`recommend_batch`**：按 `batch_size`（默认 `1024`）切分用户批次送入 GPU，避免一次性分配过大的 `sim_matrix` 显存导致 OOM（显存溢出）。注意代码中在 `recommend_batch` 内部又做了一次 `norms` 归一化，属于防御性写法（若外部已归一化则可视情况精简以省一次除法）。

#### 4. 统一推荐接口与基准测试主程序

* **`recommend_ads`**：统一封装归一化与分发逻辑，支持复用已初始化的 `gpu_matcher`，避免每次调用都重复上传广告库到显存。
* **`__main__`**：设定 `2000` 用户 × `100,000` 广告 × `128` 维、`top_k=5`，分别统计 `KDTree`、`BallTree` 与 GPU 批量矩阵乘法的耗时，并打印 `User 1` 的 Top-5 索引作交叉核对。

---

### 三、 方案对比与潜在改进点

| 维度 | `KDTree` / `BallTree` (CPU) | `GPUAdMatcher` (CuPy 矩阵乘) |
| --- | --- | --- |
| **计算模式** | 空间树索引查询 | 密集矩阵乘法 + Top-K 筛选 |
| **高维（如 128 维）表现** | 易受维度灾难影响，随维度/数据量上升变慢 | 并行度高，吞吐量强，受限于显存容量与带宽 |
| **适用阶段** | 小规模原型、低维特征或无 GPU 环境 | 中等规模全量精确召回（Exact Search） |
| **亿级/超大规模生产痛点** | 内存与查询延迟难以支撑 | 精确暴力算全库复杂度仍为 $O(U \cdot N \cdot D)$，亿级需上 ANN（如 FAISS / HNSW / IVF-PQ） |

**运行结果：**
<img width="555" height="115" alt="6c43ec23-259b-42d6-ab76-b943a89a6542" src="https://github.com/user-attachments/assets/c261007d-70e8-424f-8a61-7ab194ab40ec" />


**可进一步优化的细节：**

1. **建树与查询分离计时**：当前基准测试中 `kd_time` 和 `ball_time` 把每次 `recommend_ads` 里的 `normalize_rows` 以及建树时间都算进去了；若广告库固定，线上通常只需建一次索引/上传一次广告矩阵，重点关注单次查询延迟与吞吐。
2. **返回相似度分数**：目前仅返回索引 `indices`，实际业务中通常还会一并返回对应的余弦相似度分数用于阈值过滤或后续重排。
3. **超大库扩展**：当广告量达到百万至亿级且要求毫秒级低延迟时，精确矩阵乘或树索引会遇到瓶颈，通常会转向近似最近邻检索（ANN）库或两阶段漏斗（粗召回 + 精排）。
