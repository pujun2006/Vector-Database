Manhattan distance.py代码分为职责清晰的三个计算函数与完整的验证测试流程，同时具备**类型安全、维度校验、广播矩阵计算**与**结果一致性验证**四个方面。

---

## 一、三个核心计算函数解析

### 1. `manhattan_distance(point1, point2)`：单点对计算

* **功能**：计算两个等长向量（单对样本/坐标点）之间的 $L_1$ 距离。
* **细节处理**：
* 使用 `np.asarray(..., dtype=np.float64)` 统一转换为双精度浮点型，避免无符号整型（如 `uint8`）做减法时发生下溢，也兼容 Python 列表或元组输入。
* 检查 `p1.shape != p2.shape` 并主动抛出 `ValueError`，防止形状不一致导致隐式广播报错或结果异常。
* 返回 `float(...)`，确保结果为标准 Python 浮点数而非 NumPy 标量对象。



### 2. `paired_manhattan_distances(set_a, set_b)`：对应索引批量计算

* **功能**：计算两个点集中**同行样本**（`set_a[i]` 与 `set_b[i]`）的距离，输出一维数组，长度为样本数 $N$。
* **细节处理**：
* 强制校验输入为二维数组 `(N, D)` 且 `a.shape == b.shape`，确保一对一对齐。
* `np.sum(np.abs(a - b), axis=1)` 沿特征轴（`axis=1`）对各维度绝对差求和，向量化替代 Python `for` 循环，在大数据量下显著提升吞吐效率。



### 3. `pairwise_manhattan_matrix(set_a, set_b)`：全两两成对距离矩阵

* **功能**：计算 `set_a`（形状 `(N, D)`）中每个点与 `set_b`（形状 `(M, D)`）中**所有点**的距离，输出形状为 `(N, M)` 的二维矩阵，其中第 `(i, j)` 个元素表示 `set_a[i]` 到 `set_b[j]` 的曼哈顿距离。
* **广播机制拆解**：
1. `a[:, np.newaxis, :]` 将形状从 `(N, D)` 扩展为 `(N, 1, D)`。
2. `b[np.newaxis, :, :]` 将形状从 `(M, D)` 扩展为 `(1, M, D)`。
3. 相减与取绝对值 `np.abs(...)` 后，NumPy 自动沿大小为 `1` 的轴广播，得到中间三维张量，形状为 `(N, M, D)`（含义为：第 `i` 个 A 点、第 `j` 个 B 点、第 `k` 个维度的绝对差）。
4. `np.sum(..., axis=2)` 沿最后一个特征维度 `D` 求和，消去维轴，最终得到 `(N, M)` 的距离矩阵。



---

## 二、`__main__` 执行流程与设计要点

1. **差异化点集构造**：分别生成 `point_set_2_same`（数量同为 `10`，用于逐点与对应行距离对比）和 `point_set_2_diff`（数量为 `6`，特征维度仍为 `5`，用于演示非方阵 `(10, 6)` 成对距离矩阵）。
2. **数值一致性断言**：`assert np.allclose(distances_loop, distances_paired)` 在运行阶段校验循环结果与向量化批量结果是否一致，适合作为单元测试或回归检查。
3. **输出截断展示**：仅打印 `point_set_1[:3]` 预览前几行，避免样本量增大时终端输出过长。
<img width="589" height="516" alt="2ad6fd0e-b0d7-4593-bacc-808722b6eb1e" src="https://github.com/user-attachments/assets/75f6aac3-2304-43ff-b663-0fc61d432c82" />

---

## 三、潜在性能与内存边界提示

* **成对矩阵内存开销**：`a[:, np.newaxis, :] - b[np.newaxis, :, :]` 会构造一个大小为 `N × M × D` 的临时浮点数组。当 `N` 和 `M` 达到数万级且维度 `D` 较高时，内存占用会迅速攀升，此时建议改用分块（chunk）计算或调用 `scipy.spatial.distance.cdist(a, b, metric="cityblock")`。
* **整数精确度**：若原始数据为较大整数且要求严格整数语义，可根据数值范围评估使用 `np.int64` 还是 `np.float64`。
