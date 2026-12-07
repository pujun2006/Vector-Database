Performance Optimization for Annoy in Large-Scale Vector Retrieval.py代码是一个**面向大规模向量检索的 Annoy 基准与工程化演示脚本**。它在 `50,000` 条 `128` 维向量上，把**磁盘增量建树（`on_disk_build`）**、**余弦/角距离（`angular`）归一化预处理**、`search_k` 参数调优（`Recall@10`、平均延迟、QPS）以及 **Windows 下 `mmap` 文件句柄清理**串联在了一起。

---

### 1. 辅助函数：召回率计算与安全文件清理

* **`recall_at_k(pred_ids, gt_set)`**：统计近似检索返回的 Top-$K$ 向量 ID 与精确 Top-$K$ 集合的交集大小，再除以 `top_k`。值越接近 `1.0`，说明近似搜索保留的真实近邻越多。
* **`safe_remove_file(file_path)`**：在删除索引文件前先判断是否存在，并用 `try ... except PermissionError` 包裹 `os.remove`。这针对 Windows 下 `mmap` 文件映射句柄可能延迟释放的特点，避免清理旧文件时直接抛异常中断脚本。

---

### 2. `main()` 主流程逐段解析

#### 第 1 步：构造数据、L2 归一化与精确 Ground Truth

* 生成 `50,000` 条 `128` 维的 `float32` 向量作为库向量，生成 `50` 条 `128` 维向量作为批量查询集。
* 对库向量和查询向量分别做 L2 归一化（`data_norm`、`queries_norm`），分母加 `1e-12` 防止零向量除零。使用 `metric="angular"` 时，归一化后向量空间关系与余弦相似度一致。
* 用矩阵乘法 `data_norm @ q` 计算余弦相似度，转化为余弦距离 `1.0 - (data_norm @ q)` 后排序取前 `10` 个作为精确 Ground Truth，用于衡量近似检索的精度。

#### 第 2 步：基于 `on_disk_build` 落盘建树

* 创建 `annoy_perf_demo/vectors_128d.ann`，先清理同名旧文件。
* 实例化 `AnnoyIndex(dimension, metric)` 后**立刻调用 `annoy_index.on_disk_build(index_path)**`，让建树过程中生成的节点直接写入目标磁盘文件，降低内存峰值压力。
* 循环调用 `add_item(i, data_norm[i])` 录入向量，再调用 `annoy_index.build(num_trees)` 构建 `25` 棵随机投影树并统计耗时。
* 建树完成后执行 `annoy_index.unload()` 与 `del annoy_index`，释放构建阶段句柄，再通过 `os.path.getsize` 读取索引文件大小（MB）。

上图体现了 `mmap` 的存储与共享机制：文件区间映射至进程虚拟地址空间，多个进程可按需访问并共享底层物理内存页，契合索引持久化后多进程加载检索的场景。

#### 第 3 步：加载索引与多档 `search_k` 评测

* 新建 `loaded_index` 并调用 `loaded_index.load(index_path)` 以 `mmap` 方式加载索引，随后打印向量数、维度、树数量、建树耗时与文件体积。
* 遍历 `search_k` 为 `200`、`1000`、`3000`、`8000` 四组单次查询最大检查节点数上限：
* 批量执行 `50` 条查询，使用 `include_distances=False` 仅返回近邻 ID 列表，减少评测循环中的距离数组组装开销。
* 计算并打印平均 `Recall@10`、单次查询平均耗时（`ms`）以及批量吞吐（`QPS`）。


* 单独对第一条查询在 `search_k=3000` 下开启 `include_distances=True`，打印 Top-5 的向量 ID 与距离数值。

结合召回率与查询开销的权衡曲线来看，`search_k` 越大通常召回率越高，但遍历节点与距离计算增多会导致平均延迟上升、QPS 下降；代码中依次测试多个 `search_k` 就是为了直观呈现这一工程折中。

#### 第 4 步：释放资源与清理文件

* 在脚本末尾依次调用 `loaded_index.unload()`、`del loaded_index` 与 `safe_remove_file(index_path)`，尽量释放映射句柄并清理生成的临时索引文件。

---

### 3. 核心结构一览

| 阶段 | 关键代码 / API | 作用 |
| --- | --- | --- |
| **数据准备** | `np.linalg.norm`、`data_norm @ q` | L2 归一化向量并生成余弦距离精确 Ground Truth |
| **磁盘建树** | `on_disk_build(index_path)`、`build(25)` | 将中间树结构直接写入磁盘文件，控制建树内存占用 |
| **参数评测** | `load(index_path)`、`get_nns_by_vector(..., search_k=...)` | 对比不同 `search_k` 下的 `Recall@10`、平均延迟与 QPS |
| **资源回收** | `unload()`、`del`、`safe_remove_file()` | 释放句柄并安全清理索引文件，降低 Windows 占用报错风险 |

---
### 4. 运行结果
<img width="756" height="501" alt="bde41423-985f-4f56-8c30-2c865be44736" src="https://github.com/user-attachments/assets/2e8a1899-966c-493a-bf09-9c7819d9d187" />
