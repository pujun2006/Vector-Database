Implementation of Random Projection.py代码围绕**随机投影**的数学原理构建了一套完整的对照与统计验证实验：通过修正 $\frac{1}{\sqrt{k}}$ 缩放因子、引入稀疏投影与 `scikit-learn` 基线对比，并从**单对点误差**扩展到**多点对距离比率分布**及**维度 $k$ 收敛趋势**。

---

## 一、 核心投影函数解析

### 1. `gaussian_random_projection`：标准高斯投影

```python
r_matrix = rng.standard_normal(size=(d, k))
return (X @ r_matrix) / np.sqrt(k)

```

* 矩阵形状为 `(d, k)`，使 `X`（形状 `(N, d)`）右乘 `r_matrix` 后得到 `(N, k)` 的低维表示。
* 除以 `np.sqrt(k)` 对应公式 $z = \frac{1}{\sqrt{k}} x R$，保证每个投影分量的方差与向量长度归一化后的期望一致，避免距离尺度被放大 $\sqrt{k}$ 倍。

### 2. `achlioptas_sparse_projection`：Achlioptas 稀疏投影

```python
u = rng.random(size=(d, k))
r_sparse = np.zeros((d, k), dtype=np.float64)
scale_entry = np.sqrt(3.0)
r_sparse[u < (1.0 / 6.0)] = scale_entry
r_sparse[(u >= (1.0 / 6.0)) & (u < (1.0 / 3.0))] = -scale_entry
return (X @ r_sparse) / np.sqrt(k)

```

* 条目分布为：以概率 $\frac{1}{6}$ 取 $+\sqrt{3}$，以概率 $\frac{1}{6}$ 取 $-\sqrt{3}$，以概率 $\frac{2}{3}$ 取 $0$。
* 期望为 $0$，方差为 $\frac{1}{6}(\sqrt{3})^2 + \frac{1}{6}(-\sqrt{3})^2 + \frac{2}{3}(0)^2 = 1$，因此仍满足无偏缩放条件。
* 实际运行中 `r_sparse` 仍是密集 `float64` 数组；若处理超高维特征，通常改用 `scipy.sparse` 矩阵乘法以节省计算与内存。

### 3. `pairwise_distance_ratios`：成对距离比率统计

```python
d_orig = np.linalg.norm(X_orig[idx_a] - X_orig[idx_b], axis=1)
d_proj = np.linalg.norm(X_proj[idx_a] - X_proj[idx_b], axis=1)
valid = d_orig > 1e-12
return d_proj[valid] / d_orig[valid]

```

* 随机抽取 `num_pairs` 个不同样本对，计算投影后距离与原始距离的比值 $\frac{\Vert{}z_i - z_j\Vert{}_2}{\Vert{}x_i - x_j\Vert{}_2}$。
* 若平方欧氏距离满足 $(1 - \epsilon)\Vert{}x_i - x_j\Vert{}_2^2 \le \Vert{}z_i - z_j\Vert{}_2^2 \le (1 + \epsilon)\Vert{}x_i - x_j\Vert{}_2^2$，开方后对应的距离比值应落在 $[\sqrt{1 - \epsilon}, \sqrt{1 + \epsilon}]$ 区间内。
* `valid = d_orig > 1e-12` 防止极小或零距离导致除零异常。

---

## 二、 `main()` 四个实验模块说明

| 模块 | 做法 | 观察重点 |
| --- | --- | --- |
| **1. JL 维度下界计算** | 调用 `johnson_lindenstrauss_min_dim(n_samples=num_points, eps=eps)`，并用 `min(jl_min_k, high_dim - 1)` 设定 `low_dim` | 查看当前 $N=1000$、$\epsilon=0.2$ 下的理论维度界，并确保降维后维度小于原始维度 $D$ |
| **2. 单对点距离对比** | 对比原始距离、未除 $\sqrt{k}$ 的错误缩放、自定义高斯/稀疏投影，以及 `sklearn` 的 `GaussianRandomProjection` 与 `SparseRandomProjection` | 验证未缩放距离的放大倍数接近 $\sqrt{k}$，以及正确缩放后各投影方法在量级上的一致性 |
| **3. 多点对距离保持统计** | 抽样 5000 个点对，统计距离比值的均值、标准差及落在 $[\sqrt{1-\epsilon}, \sqrt{1+\epsilon}]$ 的比例 | 从整体分布角度检验 JL 引理描述的距离保持性质，而非仅看单对点 |
| **4. 维度 $k$ 收敛趋势** | 遍历 `k_test` 列表，计算各维度下的距离比值均值、标准差与 `[0.9, 1.1]` 命中率 | 观察随 $k$ 增大，标准差逐步减小、比值分布向 $1.0$ 收紧的集中效应 |

---

## 三、 运行结果
<img width="785" height="620" alt="f795f99f-f956-4a62-a695-a1d0c11a2398" src="https://github.com/user-attachments/assets/3b884bfd-ff10-4672-960b-c2342b14f6d2" />

---
## 四、 使用与扩展时的注意事项

1. **同一 `rng` 流的连续抽样顺序**
`main()` 中多个步骤共享同一个 `rng` 实例，每次调用都会推进随机数状态；若希望各实验完全独立可复现，可为不同子实验创建独立的 `np.random.default_rng(seed)`。
2. **默认 `delta` 参数与经验比例的关系**
`johnson_lindenstrauss_min_dim` 默认 `delta=0.1`（对应理论失败概率上界 $\le 0.1$），属于最坏情况下的保守上界；实际随机数据在抽样统计中，区间内比例往往高于理论最坏情况保守估计。
3. **数据分布与特征尺度**
当前使用 `rng.random((num_points, high_dim))` 生成 $[0, 1)$ 均匀分布数据；若输入特征量纲差异悬殊，先做标准化或中心化通常更利于评估距离保持与后续检索、聚类任务表现。
