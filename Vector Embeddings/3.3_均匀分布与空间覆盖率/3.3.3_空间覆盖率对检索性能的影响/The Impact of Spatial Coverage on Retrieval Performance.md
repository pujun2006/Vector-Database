The Impact of Spatial Coverage on Retrieval Performance.py代码由**基础工具函数**和**两套对比实验**组成，用于量化“空间覆盖率”变化时 **Recall@10** 与 **查询耗时** 的权衡关系。

---

### 一、 核心函数模块解析

| 函数 / 模块 | 核心职责 | 关键实现细节 |
| --- | --- | --- |
| `generate_vectors` | 生成高维随机向量 | 使用 `np.random.default_rng(seed)` 局部随机数生成器，输出 `float32` 数组；避免反复修改全局 `np.random.seed` 导致多处调用时种子互相干扰。 |
| `compute_pairwise_coverage` | 计算数据集的成对邻域覆盖率 | 用 `cdist(..., metric="euclidean")` 算两两欧氏距离，通过 `~np.eye(n, dtype=bool)` 剔除对角线（自身距离为 `0`），统计距离小于 `threshold` 的点对比例。 |
| `brute_force_top_k` | 全量精确检索基准 | 计算全部查询向量到全部库向量的距离并排序取前 `top_k`，返回索引矩阵与耗时（秒），作为计算 `Recall@K` 的 Ground Truth。 |
| `radius_coverage_top_k` | 模拟半径受限检索 | 先筛选出距离查询向量小于 `radius` 的候选索引，记录每条查询的候选集占全库比例（`candidate_ratios`）；候选不足 `top_k` 时空位填 `-1`，否则按距离升序截断取前 `top_k`。 |
| `calc_recall_at_k` | 计算平均召回率 | 过滤掉 `-1` 占位符后，计算预测集合与 Ground Truth 前 `top_k` 集合的交集大小占 `top_k` 的比例，再对所有查询取均值。 |

---

### 二、 两套实验逻辑说明

#### 1. `run_radius_coverage_experiment`（半径邻域覆盖实验）

* **设定与尺度参考**：生成 `2000` 条 `50` 维数据库向量和 `100` 条查询向量，先计算数据库每个点到其他点的最近邻距离均值 `mean_nn_dist`，再乘以 `[1.0, 1.08, 1.12, 1.16, 1.25]` 构造多组半径阈值。
* **原因说明**：在 `50` 维 `[0, 1)^50` 均匀分布下，点对距离集中在狭窄区间，因此倍率步长选得较细，方便观察覆盖率从低到高的跃迁。
* **输出指标**：对比不同 `radius` 下的**成对覆盖率**、**平均候选占比**、**Recall@10** 与**总耗时（ms）**。

#### 2. `run_faiss_ivf_coverage_experiment`（FAISS IVF 簇探测覆盖实验）

* **索引构建**：在 `10000` 条 `64` 维向量上训练并添加 `IndexIVFFlat`（聚类中心数 `nlist = 100`，度量方式为 `METRIC_L2`）。
* **覆盖率定义与遍历**：将 `nprobe / nlist` 作为检索阶段探测的簇空间覆盖率，依次测试 `nprobe` 为 `[1, 5, 10, 25, 50, 100]`（覆盖率从 `0.01` 到 `1.00`）。
* **容错处理**：通过 `try ... except ImportError` 捕获未安装 `faiss` 的情况，给出提示后跳过而不中断整个脚本。

---

### 三、 运行结果
<img width="780" height="580" alt="2cb54590-95a5-4505-8dbf-0f6d937a7b80" src="https://github.com/user-attachments/assets/e2b1bacd-b447-49d0-9f80-4b5665a92af8" />

---
### 四、 潜在局限与工程延伸点

1. **计时口径差异**：`radius_coverage_top_k` 内部先调用 `cdist` 算全量距离矩阵，再按半径过滤，因此它模拟的是**候选空间裁剪后的召回与排序行为**，而非跳过全量距离计算的真实加速；`run_faiss_ivf_coverage_experiment` 中 `index.search` 则体现了倒排桶裁剪带来的真实检索路径变化。
2. **数据分布单一**：当前使用均匀随机向量，高维下存在明显的距离集中现象；若换成**多簇高斯分布**或**真实文本嵌入向量**，聚类边界效应和 `nprobe` 敏感度会更贴近实际检索场景。

