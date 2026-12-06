HNSW（Hierarchical Navigable Small World）的理想平均时间复杂度为：

* **单次查询**：$O(\log N \cdot M \cdot d)$（结合束搜索参数 `efSearch` 后通常写为 $O(d \cdot (\log N \cdot M + \text{efSearch} \cdot M_{\max 0}))$）
* **单点插入**：$O(\log N \cdot \text{efConstruction} \cdot M \cdot d)$
* **全量建图**：$O(N \log N \cdot \text{efConstruction} \cdot M \cdot d)$
* **删除（以上述局部重连实现为例）**：$O(L_{\text{top}} \cdot M^3 \cdot d)$（只涉及局部邻居，与全库规模 $N$ 基本无关）

其中 $N$ 为向量总数，$d$ 为向量维度（单次距离计算代价为 $O(d)$），$M$ 为每层最大连边数基准（第 $0$ 层上限 $M_{\max 0} = 2M$）。

---

### 核心操作时间复杂度总览

| 操作阶段 | 距离计算次数（平均） | 总时间复杂度（含维度 $d$） | 关键影响因素 |
| --- | --- | --- | --- |
| **层级高度生成** | $0$ | $O(1)$ | 指数衰减因子 $m_L = 1 / \ln M$ |
| **高层贪心下降** | $O(\log N \cdot M)$ | $O(d \cdot M \log N)$ | 总层数 $O(\log_M N)$、每层平均跳数 |
| **单层 Beam Search** | $O(\text{ef} \cdot M_{\text{layer}})$ | $O(d \cdot \text{ef} \cdot M_{\text{layer}} + \text{ef} \log \text{ef})$ | 候选集宽度 `ef`、邻接表度数 |
| **单次检索（Search）** | $O(M \log N + \text{efSearch} \cdot M_{\max 0})$ | $O(d \cdot (M \log N + \text{efSearch} \cdot M_{\max 0}))$ | `efSearch`、数据内在维度 |
| **单点插入（Insert）** | $O(\text{efConstruction} \cdot M \log N)$ | $O(d \cdot \text{efConstruction} \cdot M \log N)$ | `efConstruction`、启发式裁剪 |
| **全量构建（Build）** | $O(N \log N \cdot \text{efConstruction} \cdot M)$ | $O(d \cdot N \log N \cdot \text{efConstruction} \cdot M)$ | 索引规模 $N$、并发度 |
| **局部重连删除** | $O(L_{\text{top}} \cdot M^3)$ | $O(d \cdot L_{\text{top}} \cdot M^3)$ | 被删节点最高层 $L_{\text{top}}$、邻居数 |

---

### 1. 分层结构与跳数分析

* **最大层数 $L_{\max}$**：节点层高服从几何/指数分布 $P(l \ge k) = M^{-k}$。当共有 $N$ 个节点时，最高层期望高度为：

$$E[L_{\max}] = O(\log_M N) = O\left(\frac{\log N}{\log M}\right)$$


* **跳跃表类比**：高层节点间距大（长跳边），底层节点密集（短跳边）。在满足小世界导航性的前提下，每层贪心游走只需常数级 $O(1)$ 步即可收敛到该层的局部最优，因此跨所有高层（第 $L_{\max}$ 层到第 $1$ 层）的总步数为 $O(\log N)$。每步需检查至多 $M$ 个邻居，故高层总距离计算次数为 $O(M \log N)$。

---

### 2. 单次查询（`search`）复杂度拆解

查询分为两阶段（对应前面代码中的 `search` 方法）：

1. **自顶向下贪心降维（Layer $L_{\max} \to 1$）**：
* 共有 $O(\log N)$ 层，每层访问 $O(1)$ 个节点，每个节点计算最多 $M$ 个邻居的距离。
* 耗时：$O(d \cdot M \log N)$。


2. **第 0 层束搜索（`_search_layer`）**：
* 维护大小为 `efSearch` 的动态候选集。平均情况下扩展约 $O(\text{efSearch})$ 个核心节点，每个节点遍历其最多 $M_{\max 0} = 2M$ 个邻居。
* 每次邻居评估伴随 $O(d)$ 的距离计算，以及 $O(\log(\text{efSearch}))$ 的最小堆/最大堆操作（因通常 $d \gg \log(\text{efSearch})$，堆操作可被距离计算吸收）。
* 耗时：$O(d \cdot \text{efSearch} \cdot M_{\max 0})$。



**综合查询复杂度**：


$$T_{\text{search}} = O\Big(d \cdot \big(M \log N + \text{efSearch} \cdot M_{\max 0}\big)\Big)$$

---

### 3. 插入与构建（`insert`）复杂度拆解

插入单个向量需要经历“高层定位 + 多层建边 + 邻居裁剪”：

1. **高层定位**：从 $L_{\max}$ 下降至 `node_level + 1`，代价为 $O(d \cdot M \log N)$。
2. **逐层搜索与选边**：新节点期望跨越的层数为 $E[\text{node\_level}] = \sum_{k=1}^{\infty} M^{-k} = \frac{1}{M - 1} = O(1)$（即绝大多数节点只存在于第 $0$ 层和极少数高层）。在每一层执行一次宽度为 `efConstruction` 的 Beam Search，耗时 $O(d \cdot \text{efConstruction} \cdot M)$。
3. **启发式选边与裁剪（`_select_neighbors_heuristic` / `_trim_connections`）**：
* 对约 `efConstruction` 个候选点按距离排序：$O(\text{efConstruction} \log(\text{efConstruction}))$。
* 遮挡判断需将候选点与已选出的至多 $M$ 个邻居两两计算距离，耗时 $O(d \cdot \text{efConstruction} \cdot M)$。
* 给最多 $M$ 个邻居添加反向边并触发 `_trim_connections`，单次裁剪耗时 $O(d \cdot M^2)$，总计 $O(d \cdot M^3)$（通常 $\text{efConstruction} > M^2$，主导项仍为 Beam Search）。



因此，**单点插入平均复杂度**为 $O(d \cdot \text{efConstruction} \cdot M \log N)$，**构建 $N$ 个节点的完整索引**为 $O(d \cdot N \log N \cdot \text{efConstruction} \cdot M)$。

---

### 4. 删除与局部重连（`delete_and_optimize`）复杂度拆解

标准 HNSW 通常采用**墓碑标记（Soft Delete）**，仅将节点加入 `deleted` 集合，时间复杂度为 $O(1)$，但大量删除会拉低检索速度与召回率。

如果像前面代码那样在删除时执行**局部重连修复**：

1. 节点最高层为 $L_{\text{top}}$（期望为 $O(1)$，最坏为 $O(\log N)$）。
2. 在每一层，遍历被删节点的 $O(M)$ 个邻居；对每个邻居收集二跳候选池（规模约 $O(M^2)$），并执行启发式选边（计算两两距离），单邻居耗时 $O(d \cdot M^2)$。
3. 整层重连耗时 $O(d \cdot M^3)$，跨层总耗时为 $O(d \cdot L_{\text{top}} \cdot M^3)$。

---

### 5. 理论复杂度 vs. 工程实际退化

对数级复杂度 $O(\log N)$ 依赖于数据分布具有良好的低内在维度（Intrinsic Dimensionality）与可导航性，在以下场景中实际耗时会出现显著退化：

* **高维灾难（Curse of Dimensionality）**：当真实内在维度极高时，向量间距离趋于集中（Distance Concentration），贪心搜索容易陷入局部极小值，必须大幅调高 `efSearch` 才能维持召回率，此时搜索步数会向 $O(N^\alpha)$（$0 < \alpha < 1$）退化。
* **大量软删除未清理**：若采用墓碑删除而不做局部重连或周期性重建，图上仍需遍历已删节点作为跳板，实际有效度数下降、有效步数上升。
* **距离计算主导 CPU**：在高维向量（如 $d = 768, 1536, 3072$）下，SIMD 指令优化后的距离计算仍占总耗时的 80% 以上，此时降低 $d$（如 PQ 乘积量化、SQ 标量量化或降维）比单纯调小图参数更能提升吞吐。
