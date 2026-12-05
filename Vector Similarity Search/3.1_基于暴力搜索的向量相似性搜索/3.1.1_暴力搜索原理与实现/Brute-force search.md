Brute-force search.py实现了暴力搜索**全量计算欧氏距离 + 精确返回 Top-$K$**的核心语义，同时针对**随机数隔离、精度与内存占用、Top-$K$ 选择效率**以及**输入边界校验**做了工程化升级。下面按模块逐层拆解。

---

### 一、 随机生成器隔离与数据类型优化（`generate_vector_database`）

* **局部 `Generator` 替代全局 `np.random.seed**`：原代码调用 `np.random.seed(42)` 会污染全局随机流，导致外部后续的 `np.random.rand` 依赖执行顺序。改进版通过 `seed` 参数创建独立的 `np.random.default_rng(seed)`，函数内外的随机状态互不干扰，实验可复现性更可控。
* **显式指定 `dtype=np.float32**`：`rng.random` 默认生成 `float64`（每元素 8 字节）；向量检索通常采用 `float32`（每元素 4 字节），可将内存占用直接减半，且在多数 CPU/GPU 向量算子上吞吐更高。

---

### 二、 输入校验与维度归一化（`brute_force_search`）

在进入距离计算前，函数对输入做了防御性检查与形状统一：

1. **一维查询向量升维**：若传入形状 `(d,)` 的单条向量，`q[None, :]` 将其转为 `(1, d)`，满足 `cdist` 对二维输入的约定。
2. **批量查询约束与空库保护**：当前接口定位为单条查询，因此检查 `q.shape[0] == 1`；同时判断 `db.shape[0] == 0`，避免空数据库在后续索引或分区步骤抛出不直观的错误。
3. **`k` 值裁剪**：`k = min(top_k, db.shape[0])` 防止请求的 `top_k` 大于数据库总向量数时越界。

---

### 三、 距离计算与两段式 Top-$K$ 筛选

* **全量欧氏距离计算**：`cdist(q, db, metric="euclidean").reshape(-1)` 计算查询向量与库中全部 $N$ 个向量的欧氏距离，得到长度为 $N$ 的一维距离数组。这一步依然遍历全库，因此召回率保持 100%。
* **先 `argpartition` 再局部 `argsort**`：
* 原写法 `np.argsort(distances)[:top_k]` 会对全部 $N$ 个距离做完整排序，复杂度为 $O(N \log N)$。
* 改进写法先用 `np.argpartition(distances, kth=k - 1)[:k]` 找出最小的 `k` 个候选索引（平均 $O(N)$，只保证第 `k-1` 小元素位置正确，前 `k` 个内部无序），再仅对这 `k` 个候选做 `np.argsort(distances[candidate_idx])` 排升序。当 $N$ 较大、$k$ 较小时，可省去大量无关元素的排序开销。



当数组长度增长到 $10^6$ 以上时，先分区再排序的耗时显著低于全量排序；`np.partition` 会把小于枢轴的元素放到左侧（组内未必有序），后续只需对选出的 `k` 个结果做局部排序即可得到精确顺序。

---

### 四、 主程序入口隔离（`if __name__ == "__main__":`）

将演示运行逻辑放入 `if __name__ == "__main__":` 块中，并让主流程使用独立的 `rng = np.random.default_rng(123)` 生成查询向量。这样既能直接运行看结果，又方便其他脚本安全 `import` `generate_vector_database` 和 `brute_force_search` 而不会触发顶层副作用。

---
### 五、 运行结果
<img width="746" height="90" alt="1cf654e4-464c-42da-9e10-4248e8c38f58" src="https://github.com/user-attachments/assets/3ba0745c-06e1-4b3f-998a-7b19f6084ae1" />
