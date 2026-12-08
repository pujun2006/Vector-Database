Data Loading and Basic Queries.py代码实现了一个**可复用的 FAISS 向量入库、Top-K 相似检索与索引持久化校验脚本**。它既支持从磁盘读取 `.npy` 向量文件，也能在未传路径时生成可复现的模拟向量，并验证索引落盘再加载后的检索一致性。

---

### 一、 核心函数与逻辑拆解

1. **`ensure_f32_contiguous(array, expected_dim, name)`（输入合法性与内存布局校验）**
* 检查向量数组是否为二维（`ndim == 2`）、列数是否等于 `expected_dim`、样本数是否大于 `0`。
* 调用 `np.ascontiguousarray(..., dtype=np.float32)` 将数据转为 **C 连续内存布局的 `float32**`，避免切片或非连续数组传给 FAISS 时产生隐式拷贝或异常。


2. **`load_or_generate_vectors(...)`（真实文件加载与模拟数据回退）**
* 当传入 `vectors_path` 或 `queries_path` 时，使用 `np.load()` 读取本地 `.npy` 向量文件并经过 `ensure_f32_contiguous` 校验。
* 当路径为 `None` 时，使用 `np.random.default_rng(seed)` 和 `seed + 1` 分别生成可复现的 `float32` 向量库与查询向量集，避免全局随机种子带来的状态耦合。


3. **`print_search_results(distances, indices, title)`（检索结果格式化输出）**
* 按查询向量逐行打印对应的 **Top-K 最近邻索引（`indices`）** 与 **L2 距离平方（`distances`）**。注意 FAISS 中 `IndexFlatL2` 返回的是欧氏距离的平方 $\sum_{j=1}^{d}(x_j - y_j)^2$，数值越小表示越相似。


4. **`main()`（端到端执行与持久化闭环）**
* **准备数据：** 获取 `data`（默认 `(10000, 128)`）与 `query_vectors`（默认 `(5, 128)`）。
* **建库与入库：** 初始化 `faiss.IndexFlatL2(dimension)`，打印 `is_trained`（`FlatL2` 无需训练，直接为 `True`），执行 `index.add(data)`，并校验 `index.ntotal >= k`。
* **执行检索：** 调用 `index.search(query_vectors, k)` 得到内存索引的 `distances` 与 `indices`。
* **落盘与回读校验：** 用 `faiss.write_index` 写入 `example_index.faiss`，再用 `faiss.read_index` 重新加载，执行相同查询后通过 `np.array_equal`（校验索引 ID）和 `np.allclose`（校验浮点距离误差）确认持久化前后结果一致。



---

### 二、 运行结果
<img width="726" height="686" alt="83d00fcb-ddb1-4fda-af76-de01e048574a" src="https://github.com/user-attachments/assets/29cb7d95-c9e7-49a5-82dd-03668e52af01" />
<img width="1020" height="620" alt="69a2d7bd-4816-497e-bfc9-325a9c2cfc3d" src="https://github.com/user-attachments/assets/cc8c07a3-9cc6-49c4-a9c6-4323063c4169" />


---
### 三、 关键细节与扩展说明

| 环节 | 代码做法 | 工程注意事项 |
| --- | --- | --- |
| **数据类型与维度** | 强制二维 `(N, D)` 且 `float32` | 若原始 embedding 为 `float64` 或 `float16`，需先转换；若维度不匹配，FAISS 会在 `add` 或 `search` 时报错。 |
| **索引类型选择** | `faiss.IndexFlatL2`（精确暴力检索） | 适合中小规模数据或作为召回率基线；数据量扩大到几十万、百万级以上时，通常替换为 `IndexIVFFlat`、`IndexHNSWFlat` 或 `PQ` 量化索引。 |
| **结果一致性判断** | `np.array_equal` + `np.allclose` | 精确检索下落盘重载后索引和距离应高度一致；若未来换成近似检索或跨 GPU 计算，浮点累加顺序差异可能使距离出现微小浮动。 |
| **文件管理** | 写入当前工作目录的 `example_index.faiss` | 多次运行会覆盖同名文件；若在测试脚本或 CI 中运行，可在校验完成后按需删除临时索引文件。 |
