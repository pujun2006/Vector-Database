Analysis of Criminal Suspect Relationship Networks Based on Jaccard Similarity.py代码实现了一个**基于特征集合与杰卡德相似度的嫌疑人关联网络分析与可视化流水线**，整体分为**特征构造、相似度计算、图网络构建、网络可视化**四个阶段。

---

### 1. 后端配置与模块依赖

* **`matplotlib.use("Agg")`** 放在 `import matplotlib.pyplot as plt` 之前，指定非交互式渲染后端，避免无界面环境或 IDE 后端冲突导致报错。
* **`networkx`** 用于构建无向图并管理节点、边及其属性；**`numpy`** 用于构造与运算二值特征矩阵和相似度矩阵。

---

### 2. 核心函数逐段解析

#### ① `generate_suspect_features()`：特征集合与二值矩阵构造

* 定义了 3 名嫌疑人（`张伟`、`李强`、`王磊`）及各自的特征集合（城市、车辆、设备编号等共 8 个特征）。
* 使用 `sorted(set.union(*features.values()))` 将全部特征排序，建立固定的 `feature_index` 列映射，保证多次运行输出的矩阵列顺序完全一致。
* 生成形状为 `(3, 8)` 的整型矩阵 `feature_matrix`：存在某特征记为 `1`，否则为 `0`。

#### ② `jaccard_similarity_matrix(feature_matrix)`：杰卡德相似度矩阵计算

* 杰卡德相似度衡量两个集合的重叠程度：

$$J(i, j) = \frac{\vert{}F_i \cap F_j\vert{}}{\vert{}F_i \cup F_j\vert{}}$$

* 先校验输入为二维矩阵，并将对角线初始化为 `1.0`（自身与自身完全相似）。
* 仅遍历上三角 `j > i`，通过布尔与 `mat[i] & mat[j]` 统计交集大小，布尔或 `mat[i] | mat[j]` 统计并集大小，并对称填入 `(i, j)` 与 `(j, i)`。若并集为空则相似度为 `0.0`。
* 以当前数据为例：
* **张伟与李强**：交集为 `{"IMEI编号12345", "北京"}`（2 项），并集共 6 项，$J = 2 / 6 \approx 0.3333$。
* **李强与王磊**：交集为 `{"广州", "蓝色摩托车"}`（2 项），并集共 6 项，$J = 2 / 6 \approx 0.3333$。
* **张伟与王磊**：交集为空（0 项），并集共 8 项，$J = 0.0$。



#### ③ `create_relationship_network(...)`：阈值过滤与图构建

* 校验 `similarity_matrix` 形状为 `(n, n)` 且 `threshold` 落在 `[0.0, 1.0)` 区间内。
* 添加所有嫌疑人作为图节点，并写入 `feature_count` 和 `features` 节点属性。
* 当两两相似度 `score > threshold`（默认 `0.3`）时添加无向边，记录边权重 `weight` 以及交集特征列表 `shared_features`。

#### ④ `visualize_relationship_network(...)`：关系网络绘图

* 检查空图后设置中文字体候选列表与 `axes.unicode_minus = False`，防止负号或中文显示异常。
* 使用 `nx.spring_layout(..., seed=seed)` 固定弹簧布局坐标，保证每次构图位置可复现。
* 绘制节点与边后，通过 `nx.draw_networkx_edge_labels` 在每条边上标注 `J=相似度` 与共享特征名称。

---

### 3. 运行结果
<img width="1030" height="430" alt="99fe4c61-61a6-4c1e-8e86-8487dbc347ce" src="https://github.com/user-attachments/assets/17074b9c-f748-4f05-8fda-c5ab51634a48" />
<img width="1290" height="866" alt="b4ff5a38-c70c-4dd1-8e70-afe97ee4db96" src="https://github.com/user-attachments/assets/987c8381-c598-4f3d-ad1d-9292e4ac48f8" />

---
### 4. 主流程与当前代码的潜在问题

`__main__` 中依次完成特征生成、矩阵计算、建图、控制台打印与绘图调用。实际运行时有两点值得留意：

1. **只调用了 `plt.show()` 未调用 `plt.savefig()**`：在 `Agg` 后端下不会弹出窗口，也不会自动把图片存成文件；需要导出图片时应传入 `save_path` 并调用 `plt.savefig(...)`。
2. **边标签与节点重叠风险**：当特征名称较长（如 `IMEI编号12345`）时，边标签换行文本可能与节点或线条重叠，适当增大 `figsize` 或调整 `nx.spring_layout(..., k=...)` 可改善排版。
