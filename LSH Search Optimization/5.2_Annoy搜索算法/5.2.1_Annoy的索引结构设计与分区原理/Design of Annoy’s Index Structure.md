Design of Annoy’s Index Structure.py代码完整串联了 **Annoy 近似最近邻检索**、**召回率与耗时评测**、**Windows 下 `mmap` 文件生命周期管理**，以及**单棵随机投影树分区教学原型**。整体结构分为 4 个核心模块和 3 个辅助函数。

<img width="904" height="420" alt="77d381e1-3fa9-4d87-8941-a04f3dc1de85" src="https://github.com/user-attachments/assets/288597e6-7143-46e4-81b8-586ecea04fe9" />

上图展示了二元空间划分（BSP）如何把连续空间切分为子区域并映射成树节点；Annoy 的每棵随机投影树也遵循类似思想，只是切分面来自随机采样两点的中垂超平面。

---

### 1. 辅助函数说明

* **`recall_at_k(pred_ids, gt_set)`**：计算近似检索返回的前 $K$ 个结果与精确 Top-K 集合的交集比例（<img width="89" height="40" alt="b118341b-ce3d-4ca7-8244-1d2059861fb4" src="https://github.com/user-attachments/assets/d19f5b9c-55a9-485e-9dd1-a17b2d094d45" />
），用于量化近似分区带来的精度损失。
* **`ToyRandomProjectionNode` / `build_toy_rp_tree` / `route_to_leaf**`：单棵随机投影树的教学原型，与真实 `annoy.AnnoyIndex` 解耦，用于还原三个核心动作：
1. 在当前节点子集中随机挑出两个不同点 $p$ 和 $q$，用向量差 `normal = p - q` 作为法向量、中点 `0.5 * (p + q)` 在法向量上的投影作为 `threshold`，等价于线段 $pq$ 的垂直平分超平面。
2. 按点积投影与 `threshold` 的大小关系将样本拆成 `left_idx` 和 `right_idx`，递归分裂直至子集大小不超过 `max_leaf_size`（或遇到重合点/单侧空集时提前停止，防止死循环）。
3. `route_to_leaf` 沿超平面判断逐层下沉，返回查询点落入的叶子桶索引与树深度。


* **`cleanup_stale_file(file_path)`**：在写入新索引前尝试删除旧 `.ann` 文件；若旧文件仍被 Windows 文件映射句柄占用而抛出 `PermissionError`，则跳过而不中断主流程。

---

### 2. `main()` 主流程拆解

#### 步骤 1：测试数据与精确 Ground Truth

* 使用 `np.random.default_rng(42)` 生成 `5000` 条 `64` 维 `float32` 向量与 1 个查询向量 `query_point`。
* 通过 `np.linalg.norm(data - query_point, axis=1)` 计算全量精确欧氏距离并排序取前 `top_k=5` 作为基准集合 `exact_set`。

#### 步骤 2：构建 Annoy 索引

* 创建 `AnnoyIndex(dimension, "euclidean")`，逐条调用 `add_item(i, data[i])` 录入向量（ID 为 `0` 到 `4999`）。
* 调用 `annoy_index.build(num_trees)` 构建包含 `10` 棵随机投影树的森林，并用 `time.perf_counter()` 记录建树耗时。

#### 步骤 3：落盘、`mmap` 加载与参数对比

* 将索引写入脚本同级目录下的 `annoy_cache/vectors.ann`，再通过 `mmap_index.load(index_path)` 以内存映射方式加载。
* 输出向量总数 `get_n_items()`、维度 `f`、建树耗时与文件大小，随后遍历 `search_k` 为 `50`、`200`、`1000` 三组检索步数预算，打印每次查询的 `Recall@5`、耗时及 Top-5 详情。
* 在末尾调用 `mmap_index.unload()` 与 `del mmap_index` 释放引用，避免在 Windows 下因目录清理导致 `[WinError 32]`。

#### 步骤 4：单棵随机投影树演示

* 调用 `build_toy_rp_tree` 与 `route_to_leaf` 输出查询点在单棵树中的叶子深度与候选桶大小。注意此处仅演示**单棵树**的单路径下沉；真实 `annoy` 在 `get_nns_by_vector` 中会跨多棵树使用优先队列协同搜索并受 `search_k` 限制检查节点数，因此实际候选集更大、召回率更高。

---

### 3. 运行结果
<img width="849" height="769" alt="bdc02bfd-ca26-429e-8d23-188fafae6fcd" src="https://github.com/user-attachments/assets/b5eadf9e-275a-4614-8fee-94073d899043" />

---
### 4. 可进一步扩展的实验方向

* **对比 `num_trees**`：固定 `search_k`，将 `num_trees` 从 `5` 调整到 `50`，观察建树耗时、`.ann` 文件体积与 `Recall@5` 的变化。
* **切换距离度量**：将 `metric` 从 `"euclidean"` 改为 `"angular"`，观察向量空间度量方式对近邻排序的影响（`"angular"` 对应 L2 归一化向量后的余弦距离计算）。
