Dot-product similarity.py代码用 NumPy 构建了一个完整的**点积相似度与两两相似度矩阵计算演示脚本**，涵盖向量生成、可选 $L_2$ 归一化、单对向量内积计算、集合间批量矩阵内积计算，以及结果一致性校验。

---

### 1. 整体架构与数据流

脚本分为**三个核心计算函数**和一个 **`__main__` 演示入口**，数据流向如下：

1. **生成向量集合**：通过 `generate_vectors` 生成形状为 `(size, dimensions)` 的二维浮点矩阵（默认 `float64`），可选择是否按行做 $L_2$ 归一化。
2. **批量矩阵计算**：通过 `compute_dot_product_matrix` 计算两个集合 `(N, D)` 与 `(M, D)` 之间的两两点积，得到 `(N, M)` 矩阵，其中第 `(i, j)` 个元素即 `set_1[i] · set_2[j]`。
3. **单向量计算与校验**：通过 `compute_dot_product_similarity` 计算两个一维向量的点积，并用 `np.isclose` 断言校验它与矩阵对应位置 `raw_dot_matrix[0, 0]` 数值一致。
4. **对比输出**：同时打印未归一化向量集合的点积矩阵（受方向夹角与模长共同影响）和归一化后的点积矩阵（数值等价于余弦相似度，范围在 $[-1, 1]$ 内）。

---

### 2. 逐模块详细解析

#### `generate_vectors(size, dimensions, normalize=False, seed=None)`

* **参数校验**：`size` 和 `dimensions` 必须大于 `0`，否则抛出 `ValueError`，防止生成空维度或非法形状的数组。
* **可复现随机数生成**：使用 `np.random.default_rng(seed)` 替代全局 `np.random.seed(seed)`。独立的 `Generator` 实例更现代、安全，且传入不同 `seed`（如 `42` 和 `100`）能保证 `set_1` 与 `set_2` 独立随机、互不相同。
* **L2 归一化与除零保护**：
* `np.linalg.norm(vectors, axis=1, keepdims=True)` 计算每行向量的欧氏模长（$L_2$ 范数），`keepdims=True` 保持 `(size, 1)` 形状以便广播除法。
* `np.divide(..., out=np.zeros_like(vectors), where=norms > 1e-12)` 在模长大于阈值时执行除法，若遇到零向量或极小模长向量则安全输出 `0`，避免 `ZeroDivisionError` 或 `NaN`。



#### `compute_dot_product_similarity(vector_1, vector_2)`

* **输入标准化与维度检查**：使用 `np.asarray(..., dtype=np.float64)` 统一数据类型；要求两者都必须是一维向量（`ndim == 1`）且形状完全一致（`shape` 相同），否则抛出明确的 `ValueError`。
* **内积计算与标量转换**：调用 `np.dot(v1, v2)` 计算 $\sum_i v_{1,i} v_{2,i}$，并用 `float(...)` 转成标准 Python 浮点数返回，方便后续格式化或序列化。

#### `compute_dot_product_matrix(set_1, set_2)`

* **二维集合校验**：检查两个输入是否为二维矩阵 `(N, D)` 和 `(M, D)`，并校验特征维度 `shape[1]` 是否相等。
* **矩阵乘法加速**：通过 `s1 @ s2.T` 完成批量内积运算。若 `s1` 形状为 `(5, 4)`、`s2` 形状为 `(5, 4)`，则 `s2.T` 为 `(4, 5)`，结果矩阵形状为 `(5, 5)`，一次性求出所有 25 对向量的点积。

#### `__main__` 执行与验证逻辑

* **原始点积 vs. 归一化点积**：分别用 `normalize=False` 和 `normalize=True` 生成两组向量。未归一化时，点积大小会随向量模长放大；归一化后，每个向量模长为 `1`，点积严格等于余弦相似度。
* **单元测试断言**：`assert np.isclose(pair_dot, raw_dot_matrix[0, 0])` 验证单向量函数与矩阵乘法在浮点数精度容差内完全一致。
* **可读性打印**：使用 `np.round(..., 4)` 保留 4 位小数输出向量与矩阵，便于肉眼核对数值。

---

### 3. 运行结果
<img width="520" height="535" alt="e8edc9b3-b8f0-4b01-87b6-4c89d42df637" src="https://github.com/user-attachments/assets/bdccdf38-ab7a-4902-aee1-b781f94495ad" />
<img width="526" height="229" alt="7be981f9-e1c0-4b80-b851-f8ea2b60d7bf" src="https://github.com/user-attachments/assets/6c7af325-b979-49cf-ad77-21166cfe7f91" />


---
### 4. 工程细节与潜在改进点

| 方面 | 当前实现特点 | 进阶优化方向 |
| --- | --- | --- |
| **数据类型** | 固定使用 `np.float64`，数值精度高 | 大规模检索或深度学习推理场景可支持 `float32` / `float16` 以降低内存与显存占用 |
| **边界数值** | 处理了范数接近 `0` 的情况 | 若输入包含 `NaN` 或 `Inf`，可在校验阶段增加 `np.isfinite` 检查 |
| **计算规模** | 适合中小规模内存矩阵乘法 | 向量库或海量候选集检索时，通常会结合分块计算或近似内积索引（如 FAISS `IndexFlatIP` / HNSW） |
