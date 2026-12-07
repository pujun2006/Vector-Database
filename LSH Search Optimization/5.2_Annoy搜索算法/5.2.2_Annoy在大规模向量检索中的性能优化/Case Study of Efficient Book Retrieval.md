Case Study of Efficient Book Retrieval.py代码以“10 万本图书 × 128 维特征向量”为模拟场景，展示如何用 **Annoy** 构建持久化索引、对比不同 `search_k` 参数下的检索耗时与召回率（`Recall@5`），并在 Windows 环境下安全清理内存映射文件。

---

### 1. 辅助函数说明

* **`recall_at_k(pred_ids, gt_set)`**：计算近似检索返回的 Top-K 图书 ID 与精确最近邻集合的交集占比（<img width="90" height="40" alt="77d81271-de26-42ba-a192-90592eee5caf" src="https://github.com/user-attachments/assets/1a3aeedf-4cfb-4fa9-867d-47890cb6cf04" />
），用于衡量近似搜索保留了多少真实相似图书。
* **`safe_remove_file(file_path)`**：在删除 `.ann` 索引文件前先检查文件是否存在，并用 `try ... except PermissionError` 捕获占用异常。这能缓解 Windows 下内存映射（`mmap`）句柄延迟释放导致的删除报错。

---

### 2. `main()` 主流程拆解

#### 步骤 1：模拟图书库向量与精确基准

* 使用 `rng = np.random.default_rng(42)` 生成 `100,000` 条 `128` 维的 `float32` 向量作为图书特征库，并生成 `1` 条 `128` 维的 `query_vector` 作为用户查询向量。相比默认的 `float64`，`float32` 可将原始向量内存与磁盘占用减半。
* 用 `np.linalg.norm(book_vectors - query_vector, axis=1)` 暴力计算全量欧氏距离并排序取前 `5` 名，记录耗时 `exact_elapsed_ms` 与集合 `exact_set`，作为后续评估召回率与加速效果的参照。

#### 步骤 2：构建并持久化 Annoy 索引

* 创建目录 `library_annoy_demo` 与索引路径 `library_annoy_index.ann`，先清理可能残留的同名旧文件。
* 实例化 `AnnoyIndex(vector_dimension, metric="euclidean")`，逐条调用 `add_item(i, book_vectors[i])` 写入 `100,000` 个向量。
* 调用 `annoy_index.build(num_trees=50)` 构建包含 `50` 棵随机投影树的森林并计时，随后通过 `save(index_path)` 落盘，并调用 `unload()` 与 `del` 释放构建阶段对象。

从近似检索的召回率、延迟与吞吐变化关系可见，放宽搜索步数预算能提升召回率，但检索耗时也会随之增加；代码中测试多档 `search_k` 正是为了观察这一权衡。

#### 步骤 3：内存映射加载与多档 `search_k` 对比

* 新建 `loaded_index` 并调用 `loaded_index.load(index_path)`，通过 `mmap` 方式加载索引。
* 分别在 `search_k` 为 `500`、`2000`、`6000` 下执行查询：
* `search_k` 是单次查询**最多检查的节点总数**（用于控制搜索步数上限，而非树的数量）。
* 记录每次的 `Recall@5`、查询毫秒数（`query_ms`）以及排名第一的图书 ID 与距离。



#### 步骤 4：结果输出、统计汇总与句柄释放

* 在 `search_k=2000` 下打印前 `5` 本相似图书的 ID、欧氏距离以及向量的前 `4` 维预览（避免一次性打印全部 `128` 维导致输出过长）。
* 输出图书总数、维度、`.ann` 文件大小（MB）、建树数量（`50`）、建树耗时与 `search_k` 统计信息。
* 最后依次调用 `loaded_index.unload()`、`del loaded_index` 与 `safe_remove_file(index_path)`，回收映射句柄并尝试清理临时文件。
<img width="855" height="619" alt="9b4ab8fd-b6f4-4387-ba20-43b5cedd9bbf" src="https://github.com/user-attachments/assets/239e0dff-1648-4f53-ba3e-970a9cc61337" />

---

### 3. 关键模块一览

| 模块 | 核心 API / 逻辑 | 作用 |
| --- | --- | --- |
| **数据与基准** | `np.linalg.norm`、`np.argsort` | 生成 `float32` 向量库并计算精确欧氏距离 Top-5 |
| **建树与落盘** | `add_item`、`build(50)`、`save` | 构建 50 棵随机投影树并序列化为 `.ann` 索引文件 |
| **效率评测** | `load`、`get_nns_by_vector(..., search_k=...)` | 对比不同节点搜索预算下的 `Recall@5` 与查询延迟 |
| **安全清理** | `unload()`、`del`、`safe_remove_file()` | 释放映射引用并安全清理索引文件 |
