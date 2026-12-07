Computational Complexity of Distances Between Vectors.py代码是一个**面向复杂度验证的基准测试脚本**，用于测量使用 `scipy.spatial.distance.cdist` 计算 $N$ 个 $D$ 维向量全量成对欧氏距离时的耗时，并通过控制变量分别观察样本数 $N$（预期按 $O(N^2)$ 增长）和特征维度 $D$（预期按 $O(D)$ 增长）对运行时间的影响。

---

### 一、 核心函数与实验设计

#### 1. `benchmark_pairwise_euclidean(data, repeats=5)`

* **作用**：测量单次调用 `cdist(data, data, metric="euclidean")` 的平均耗时（秒）。
* **关键机制**：
* **输入校验**：要求 `data` 为非空二维数组 `(N, D)`，否则抛出 `ValueError`。
* **预热运行**：先执行一次 `_ = cdist(...)`，减少首次调用动态库加载、缓存冷启动或线程初始化带来的首轮偏差。
* **高精度多次采样**：循环 `repeats` 次，使用 `time.perf_counter()` 记录单调高精度时钟差值，最后返回 `np.mean(elapsed_list)`。
* **复杂度标注**：全量成对距离矩阵大小是 `(N, N)`，每对向量需计算 $D$ 维差值平方和并开方，因此理论时间复杂度为 $O(N^2 \cdot D)$，空间复杂度为 $O(N^2)$。



#### 2. `run_n_scaling_experiment(n_values, dim=50, seed=42)`

* **作用**：**固定维度 $D$**，依次测试不同样本量 `N` 下的平均耗时，并计算相邻规模的时间倍率（`Time Ratio`）与理论成对数量倍率（`N^2 Ratio`）。
* **验证逻辑**：当 `N` 每次翻倍（如 `100 -> 200 -> 400 -> 800 -> 1600`）且 `D` 保持不变时，成对数量按 $4.00\text{x}$ 增长；若实测 `Time Ratio` 逐渐接近 `4.00x`，说明耗时主要由 $O(N^2)$ 项主导。

#### 3. `run_d_scaling_experiment(d_values, n=500, seed=42)`

* **作用**：**固定样本量 $N$**，依次测试不同维度 `D` 下的平均耗时，并对比 `Time Ratio` 与 `D Ratio`。
* **验证逻辑**：当 `D` 每次翻倍（如 `16 -> 32 -> 64 -> 128 -> 256`）且 `N` 保持不变时，计算总量与 `D` 成正比，期望 `Time Ratio` 接近 `2.00x` 的线性增长。

#### 4. 主程序入口（`if __name__ == "__main__":`）

* 分别调用 `run_n_scaling_experiment` 和 `run_d_scaling_experiment`，使用 `np.random.default_rng(seed)` 生成独立可复现的均匀分布随机矩阵 `[0, 1)`，将两类缩放实验分开打印成对齐表格。

---

### 二、 运行结果
<img width="770" height="456" alt="7218afd1-036d-43b1-90dd-40b8d537fe30" src="https://github.com/user-attachments/assets/4dd01ffe-6fe1-4d51-b7db-e722e028e19a" />

---
### 三、 实测解读与工程细节

* **小规模阶段倍率偏低属正常现象**：当 `N` 较小（如 `100` 到 `200`）或 `D` 较小时，单次计算耗时仅零点几毫秒，函数调用开销、CPU 缓存命中和 SIMD 并行度会使前期 `Time Ratio` 低于理论倍率；随着 `N` 或 `D` 增大，算术与内存带宽开销占主导，倍率会更贴近理论值。
* **时间与空间双重代价**：脚本重点打印时间倍率，但 `cdist(data, data)` 会一次性分配 `(N, N)` 浮点矩阵（空间复杂度 $O(N^2)$）；若后续把 `N` 继续放大到数万级，内存占用和缓存未命中会显著影响实际运行曲线。
