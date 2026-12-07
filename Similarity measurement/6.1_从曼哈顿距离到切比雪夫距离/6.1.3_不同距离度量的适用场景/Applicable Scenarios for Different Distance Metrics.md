Applicable Scenarios for Different Distance Metrics.py代码通过 **NumPy** 生成随机三维点集与目标点，调用 **SciPy** 计算每个点到目标点的**欧氏距离（$L_2$）**、**曼哈顿距离（$L_1$）**和**切比雪夫距离（$L_\infty$）**，并在校验输入形状后以对齐表格输出。

---

### 一、 核心函数与模块说明

#### 1. `validate_inputs(point_set, target_point)`

* **功能**：统一校验并标准化 `point_set` 与 `target_point` 的数组维度、非空性与特征数一致性。
* **处理逻辑**：
* 先用 `np.asarray()` 转换输入，检查 `point_set` 是否为二维非空数组 `(N, D)`。
* 兼容 `target_point` 的两种常见形状：`(1, D)`（取 `tgt[0]` 降为一维）或 `(D,)`，其余形状均抛出 `ValueError`。
* 校验 `pts.shape[1] == tgt_1d.shape[0]`，防止跨维度计算报错。
* 返回形状分别为 `(N, D)` 和 `(D,)` 的 `pts` 与 `tgt_1d`。



#### 2. `calculate_distances(point_set, target_point)`

* **功能**：逐点计算 `point_set` 中每个样本到 `target_point` 的三种距离，并以字典列表返回。
* **距离调用细节**：
* `euclidean(point, tgt)`：计算 $\sqrt{\sum_{i=1}^{D} (p_i - t_i)^2}$，用 `float()` 转为标准浮点数。
* `cityblock(point, tgt)`：计算 $\sum_{i=1}^{D} \vert{}p_i - t_i\vert{}$，即曼哈顿距离。
* `chebyshev(point, tgt)`：计算 $\max_{1 \le i \le D} \vert{}p_i - t_i\vert{}$，即切比雪夫距离。


* **返回结构**：形如 `[{"euclidean": ..., "manhattan": ..., "chebyshev": ...}, ...]`，字段语义明确，便于后续按名称读取。

#### 3. `format_aligned_table(distances)`

* **功能**：将距离结果格式化为固定列宽的纯文本表格。
* **对齐设计**：表头使用纯 ASCII 字符（`Index`、`Euclidean (L2)`、`Manhattan (L1)`、`Chebyshev (L_inf)`），避免中英文全角字符宽度差异导致终端列错位；数值统一保留 4 位小数（`:.4f`）。

#### 4. 主程序入口（`if __name__ == "__main__":`）

* **可复现随机数据**：通过 `np.random.seed(42)` 固定随机种子，生成 `5` 个 `3` 维整数点（取值 `[0, 10)`）以及 `1` 个形状 `(1, 3)` 的目标点。
* **结果展示**：依次打印原始点集、一维化后的目标点向量，以及各点对应的三种距离对比表。

---

### 二、 运行结果
<img width="685" height="490" alt="caa021e8-692a-4106-9159-a6b7db9e6bbf" src="https://github.com/user-attachments/assets/02405049-508c-4fa2-a55e-a8f43329b3e0" />

---
### 三、 数学大小关系与实现特点

* **数值大小规律**：对任意向量差 $\Delta = p - t$，同一对点的三种距离恒满足：

$$D_{\text{Chebyshev}} \le D_{\text{Euclidean}} \le D_{\text{Manhattan}}$$



（当且仅当向量差仅在 1 个维度非零时三者相等；当各维度差值相等时，$D_{\text{Chebyshev}}$ 最小、$D_{\text{Manhattan}}$ 最大）。
* **性能与扩展性**：当前循环逐点调用 SciPy 函数适合中小规模数据集（几十到几千条）；若后续处理大规模点集或需要距离矩阵，可进一步替换为 NumPy 广播向量化或 `scipy.spatial.distance.cdist`。
