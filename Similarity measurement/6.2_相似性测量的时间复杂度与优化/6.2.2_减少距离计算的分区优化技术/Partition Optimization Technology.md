Partition Optimization Technology.py代码通过基准测试（Benchmark）**对比了基于 **KD-Tree** 的空间分区最近邻检索与**暴力搜索（Brute Force）在建树耗时、查询耗时和检索结果一致性上的表现，并分别在低维（`D=3`）与较高维度（`D=32`）下观察分区剪枝效率的变化。

---

### 一、 核心函数与模块说明

#### 1. `brute_force_knn(data, queries, k)`

* **作用**：充当精确检索的**基准真值（Baseline）**，对每个查询点计算与全部 `data` 向量的欧氏距离并取前 `k` 小索引与距离。
* **实现细节**：
* 校验 `k` 是否落在合法区间 `[1, n_samples]` 内，越界时抛出 `ValueError`。
* 预分配 `(m_queries, k)` 的距离数组与索引数组，逐查询计算 `np.linalg.norm(data - query, axis=1)`，并用 `np.argsort(dists)[:k]` 选出前 `k` 个最近邻。



#### 2. `run_partition_benchmark(...)`

* **作用**：完成一次完整的“建树 → 查询计时 → 暴力对比 → 结果校验 → 打印指标”实验流程。
* **核心阶段**：
1. **数据生成**：使用 `np.random.default_rng(seed)` 生成形状 `(data_size, dimensions)` 的样本库 `data` 与 `(query_size, dimensions)` 的查询集 `queries`。
2. **分区建树计时**：调用 `KDTree(data, leaf_size=30, metric="euclidean")` 构建空间划分树，并用 `time.perf_counter()` 记录建树耗时（`build_time`）。`leaf_size=30` 控制叶节点样本阈值，用于平衡树深度与叶内暴力扫描开销。
3. **多轮查询计时与预热**：先执行一次 `.query(queries, k=k)` 预热，再循环 `repeats` 次记录查询耗时并取均值，降低单次计时抖动。暴力搜索同样经过预热与 `repeats` 次求均值。
4. **精确性断言**：使用 `np.array_equal` 校验最近邻索引是否完全相同，使用 `np.allclose(..., atol=1e-12)` 校验距离数值是否在浮点误差范围内一致。
5. **指标输出**：打印规模参数、建树耗时、KD-Tree 与暴力搜索的平均查询耗时、查询加速比（`bf_query_time / kd_query_time`）以及校验结论。



#### 3. 主程序对比实验（`if __name__ == "__main__":`）

* **低维实验（`dimensions=3`）**：空间划分剪枝效果通常较明显，查询加速比往往较高。
* **较高维实验（`dimensions=32`）**：在 `N=5000`、`D=32` 下观察随维度升高，KD-Tree 剪枝率下降对查询耗时与加速比的影响。

---

### 二、 运行结果
<img width="530" height="350" alt="ad88a619-43d2-44d1-9acf-265f8a0a6f1f" src="https://github.com/user-attachments/assets/72b347ef-405d-4598-9ba5-309805e10faf" />

---
### 三、 关键设计与工程特点

* **区分离线建树与在线查询**：KD-Tree 提前划分空间需要额外的建树时间与树节点内存；只有当查询次数较多且维度适中时，查询阶段省下的距离计算才能摊薄建树成本。
* **保证“精确一致”而非近似**：KD-Tree 属于精确空间索引，通过 `assert` 强制验证其与暴力搜索的 Top-K 结果一致，确保剪枝不会漏掉真实最近邻。
* **可扩展方向**：若后续将 `dimensions` 继续扩大到数百维或 `data_size` 升至数十万级，可进一步补充内存占用统计，或将 `KDTree` 与 `BallTree`、近似最近邻（ANN）方法做横向对比。
