Similarity calculation.py代码展示了如何用 NumPy 实现**欧氏距离**与**余弦相似度**，并与 `scipy.spatial.distance` 的标准函数交叉验证，同时加入了**零向量保护**、**余弦值区间裁剪**和**现代随机数生成器 `default_rng`**。

<img width="565" height="640" alt="08c60ba0-1c28-4bf8-bd2f-5c39ae754c28" src="https://github.com/user-attachments/assets/227979ad-fd13-4466-95fa-f2b2bdddb47c" />

从图中可以看到，余弦相似度反映两个向量夹角方向（单位圆/方向一致性），而欧氏距离反映两点之间的直线空间距离，两者共同刻画向量接近程度。

---

### 一、 欧氏距离计算：`calculate_euclidean_distance`

```python
def calculate_euclidean_distance(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    a = np.asarray(vec_a, dtype=np.float64)
    b = np.asarray(vec_b, dtype=np.float64)
    return float(np.linalg.norm(a - b))

```

* **统一类型与数组化**：`np.asarray(..., dtype=np.float64)` 兼容 Python `list` 或其他数值数组输入，并使用 `float64` 保持计算精度。
* **范数计算**：`np.linalg.norm(a - b)` 直接计算差向量 $a - b$ 的 $L_2$ 范数 $\sqrt{\sum_i (a_i - b_i)^2}$，写法简洁且数值稳定；最后转成原生 Python `float` 方便格式化输出。

---

### 二、 余弦相似度计算：`calculate_cosine_similarity`

```python
def calculate_cosine_similarity(
    vec_a: np.ndarray, vec_b: np.ndarray, eps: float = 1e-12
) -> float:
    a = np.asarray(vec_a, dtype=np.float64)
    b = np.asarray(vec_b, dtype=np.float64)
    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a <= eps or norm_b <= eps:
        return 0.0
    sim = float(np.dot(a, b)) / (norm_a * norm_b)
    return float(np.clip(sim, -1.0, 1.0))

```

* **零向量/极小模长保护**：余弦相似度公式为 $\frac{a \cdot b}{\Vert{}a\Vert{}_2 \Vert{}b\Vert{}_2}$。当任一向量接近零向量（`norm <= eps`）时，分母趋近于 `0` 会导致除以零或 `NaN`；此处直接返回 `0.0` 避免异常。
* **浮点越界裁剪**：浮点运算在两个几乎完全同向的向量上可能算出 `1.0000000000000002` 等略超 $[-1.0, 1.0]$ 的值，`np.clip(sim, -1.0, 1.0)` 可将其安全约束在合法区间内。

---

### 三、 主程序与 SciPy 交叉验证

```python
if __name__ == "__main__":
    rng = np.random.default_rng(42)
    vector_a = rng.random(3)
    vector_b = rng.random(3)

```

* **`default_rng(42)` 隔离随机状态**：创建独立的随机数实例生成两个 3 维向量 `vector_a` 与 `vector_b`，避免污染全局随机种子。
* **SciPy 结果转换**：`scipy.spatial.distance.cosine(u, v)` 返回的是**余弦距离**（$1 - \cos\theta$），因此打印相似度时需要用 `1.0 - cosine(vector_a, vector_b)` 还原为余弦相似度，与自定义函数结果相互印证。
---
### 四、 运行结果
<img width="476" height="165" alt="070c2633-c196-4368-9918-9b711ed7f63c" src="https://github.com/user-attachments/assets/b57f076f-f891-47c2-9535-900f263d54b1" />

