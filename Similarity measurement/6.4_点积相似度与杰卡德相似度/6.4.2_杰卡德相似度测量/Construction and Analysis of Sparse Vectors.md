Construction and Analysis of Sparse Vectors.py代码使用 NumPy 与 SciPy 构建了一个**二维稀疏向量矩阵生成与稀疏度分析原型**。它通过随机掩码构造带零值的特征矩阵并转换为压缩稀疏行（CSR）格式，随后统计全局密度、零值比例、逐行非零分布以及 CSR 与稠密矩阵的内存占用对比。

---

### 1. 整体架构与执行流程

整个脚本分为**稀疏矩阵构造**、**多维稀疏性分析**和**报告输出**三个阶段：

1. **构造稀疏向量（`generate_sparse_vectors`）**：生成指定行列规模的随机浮点数矩阵，按目标非零密度 `density` 生成布尔掩码保留部分非零值、其余置 `0.0`，再封装为 `scipy.sparse.csr_matrix`。
2. **稀疏性分析（`analyze_sparsity`）**：将输入统一转为 CSR 格式，计算全局非零元素数（`nnz`）、非零密度、零值比例、每行非零个数与密度，并对比 CSR 结构与等价稠密数组的字节数。
3. **结果汇总与打印（`__main__`）**：以 `5 x 10` 矩阵、`density = 0.2` 运行示例，将稀疏矩阵还原为稠密视图打印，并逐项输出稀疏性分析报告。

---

### 2. 核心函数逐一解析

#### `generate_sparse_vectors(vector_count, dimensions, density=0.2, seed=42)`

* **参数校验**：检查 `vector_count` 和 `dimensions` 为正整数，且 `density` 落在 `(0.0, 1.0]` 区间内，非法输入直接抛出 `ValueError`。
* **隔离随机源生成**：使用 `np.random.default_rng(seed)` 构造独立随机数生成器，分别生成 `float64` 随机值矩阵 `values` 与稀疏掩码 `mask`（`rng.random(...) < density`）。
* **CSR 格式转换**：通过 `np.where(mask, values, 0.0)` 筛出非零值后调用 `sparse.csr_matrix(...)`，使矩阵按行压缩存储非零元素与索引，便于后续行切片与稀疏矩阵乘法。

#### `analyze_sparsity(csr_mat)`

* **稀疏矩阵校验**：用 `sparse.issparse(csr_mat)` 校验输入类型，并通过 `.tocsr()` 确保按行压缩结构读取 `indptr`、`indices` 与 `data`。
* **全局与逐行指标统计**：
* `nnz` 为实际非零元素总数；`density = nnz / total_elements` 表示非零比例，`zero_ratio = 1.0 - density` 表示零值比例。
* `np.diff(csr.indptr)` 利用行偏移指针相邻差值直接得到每个向量的非零维度数，再除以 `cols` 得到各行非零密度。


* **存储占用对比**：累加 `csr.data.nbytes`、`csr.indices.nbytes` 与 `csr.indptr.nbytes` 得到 CSR 实际存储字节数，并与 `total_elements * itemsize` 的稠密占用做对比。

---

### 3. 运行结果
<img width="780" height="395" alt="5ea2ff61-3a4b-4ba4-a27c-93b7916b7875" src="https://github.com/user-attachments/assets/e33987a4-5667-4b40-aed6-12a53496b1a9" />

---
### 4. 工程细节与实践考量

| 维度 | 当前实现特点 | 实际应用中的补充考量 |
| --- | --- | --- |
| **抽样波动** | 小样本（如 `5 x 10 = 50` 个元素）下实际 `nnz` 与 `density` 会有随机波动 | 维度较大或需严格固定每行非零数时，可按行精确采样而非全局伯努利掩码 |
| **存储收益临界点** | 显式统计 `csr_bytes` 与 `dense_bytes` | 当矩阵极小或密度较高时，索引数组开销可能接近甚至超过稠密存储；高维低密度场景压缩收益最明显 |
| **后续计算衔接** | 返回 `csr_matrix`，可直接参与稀疏内积或检索计算 | 若需频繁按列访问或做列统计，可转换为 `csc_matrix` 或结合倒排索引使用 |
