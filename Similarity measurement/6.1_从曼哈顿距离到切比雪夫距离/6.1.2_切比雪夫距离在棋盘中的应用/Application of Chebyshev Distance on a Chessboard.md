Application of Chebyshev Distance on a Chessboard.py代码使用 **NumPy** 计算二维网格（默认 `8x8` 棋盘）上的**切比雪夫距离**（Chebyshev distance），在棋盘语境下恰好等于**国王从起点走到目标点的最少步数**（因为国王每次可以向横、纵或对角线 8 个方向移动一格，对角线一步可同时推进横纵坐标各 1 格）。

---

### 核心数学原理

对于两个二维坐标 $A = (x_1, y_1)$ 和 $B = (x_2, y_2)$：

* **切比雪夫距离（国王最少步数）**：

$$D_{\text{Chebyshev}}(A, B) = \max(\vert{}x_1 - x_2\vert{}, \vert{}y_1 - y_2\vert{})$$



横纵方向分别需要走 $\vert{}x_1 - x_2\vert{}$ 和 $\vert{}y_1 - y_2\vert{}$ 格，每次斜走可让两者同时减 1，因此总步数由较大差值决定。
* **曼哈顿距离（仅横纵走步数）**：

$$D_{\text{Manhattan}}(A, B) = \vert{}x_1 - x_2\vert{} + \vert{}y_1 - y_2\vert{}$$



不允许斜走时，必须把横纵差值分开走完，因此通常大于或等于切比雪夫距离。

---

### 逐函数与模块解析

#### 1. `chebyshev_distance(point1, point2) -> int`

* **作用**：计算**单个点对**之间的切比雪夫距离。
* **关键细节**：
* `np.asarray(..., dtype=np.int64)` 将输入统一转为 64 位整数数组，避免溢出或浮点误差。
* 检查 `p1.shape != p2.shape` 并在维度不一致时抛出 `ValueError`。
* `np.max(np.abs(p1 - p2))` 先求坐标差绝对值，再取最大值，最后用 `int()` 转成原生 Python 整型返回。



#### 2. `validate_board_coords(coords, board_size=8) -> None`

* **作用**：校验坐标是否合法地落在 `[0, board_size)` 索引区间内。
* **关键细节**：
* 使用 `np.any(arr < 0) or np.any(arr >= board_size)` 检查越界坐标。
* 适用于一维单点、二维点集 `(N, 2)` 或三维网格坐标，只要超出棋盘范围就会抛出 `ValueError`。



#### 3. `batch_king_steps(points, target, board_size=8) -> np.ndarray`

* **作用**：**向量化批量计算** `N` 个起点到达同一 `target` 的最少步数。
* **关键细节**：
* `tgt = np.asarray(target, dtype=np.int64).reshape(1, -1)` 将目标点重塑为 `(1, 2)`，从而利用 NumPy **广播机制（Broadcasting）** 与形状为 `(N, 2)` 的 `pts` 直接相减。
* 严格校验 `pts.ndim == 2` 且第二维为 `2`，并调用 `validate_board_coords` 确保起点和目标点都在棋盘内。
* `np.max(np.abs(pts - tgt), axis=1)` 沿 `axis=1`（每个点的两个坐标分量）取最大值，输出形状为 `(N,)` 的一维数组。



#### 4. `build_king_distance_board(target, board_size=8) -> np.ndarray`

* **作用**：生成整张 `board_size x board_size` 棋盘的距离矩阵，矩阵中 `(r, c)` 位置的值代表该格到 `target` 的最少步数。
* **关键细节**：
* `np.meshgrid(np.arange(board_size), np.arange(board_size), indexing="ij")` 生成行索引矩阵 `rows` 和列索引矩阵 `cols`，形状均为 `(board_size, board_size)`。
* `np.stack([rows, cols], axis=-1)` 组合成形状 `(board_size, board_size, 2)` 的坐标网格。
* `np.max(np.abs(grid_coords - tgt), axis=-1)` 对每个格子计算到 `target` 的切比雪夫距离，输出形状 `(board_size, board_size)` 的二维矩阵，目标点位置数值为 `0`。



#### 5. 主程序测试段（`if __name__ == "__main__":`）

1. **固定随机种子**：`np.random.seed(42)` 保证每次运行生成的 10 个随机点与 1 个目标点完全一致，方便复现。
2. **结果一致性校验**：用列表推导调用 `chebyshev_distance` 得到 `steps_loop`，再调用 `batch_king_steps` 得到 `steps_batch`，通过 `assert np.array_equal(...)` 验证向量化结果与逐点循环完全一致。
3. **距离指标对比**：计算 `manhattan_steps`（`axis=1` 求和），与 `steps_batch` 并排打印，直观体现斜走节省的步数。
4. **全景距离热图/矩阵**：打印整张 `8x8` 距离矩阵，以目标点为中心呈同心正方形向外逐层递增（1, 2, 3...）。

---

### 运行结果
<img width="505" height="615" alt="29ab8bda-45fd-4581-b303-3fd76bf13d07" src="https://github.com/user-attachments/assets/08d0704c-0fa3-4290-a8be-a4df0e7872bc" />

---
### 潜在改进点

* **校验逻辑微调**：`batch_king_steps` 中若 `target` 传入三维或空数组，`.reshape(1, -1)` 不会报错，但 `tgt.shape[1] != 2` 会在后续拦截；更严谨的做法是先校验 `target` 维度再 `reshape(1, 2)`。
* **步数上限性质**：在 `8x8` 棋盘（索引 `0..7`）上，任意两点间的切比雪夫距离最大不超过 `7` 步。
