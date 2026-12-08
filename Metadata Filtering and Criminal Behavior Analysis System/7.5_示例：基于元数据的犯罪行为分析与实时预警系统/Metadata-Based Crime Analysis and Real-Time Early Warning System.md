Metadata-Based Crime Analysis and Real-Time Early Warning System.py代码实现了一个**基于元数据过滤、向量相似度检索与风险规则评估的案件分析预警系统**，由五个基础组件（`DataPreprocessor`、`MetadataManager`、`SearchAndAnalysis`、`RealTimeAlert`、`SystemLogger`）和一个编排入口（`CrimeAnalysisSystem`）组成。

---

### 1. 基础组件解析

#### （1）`DataPreprocessor`：向量归一化与特征编码

* `normalize_vector(vector)`：将输入转为 `float32` 数组并除以 L2 范数（零范数时保持原向量），确保后续余弦相似度计算尺度一致。
* `encode_case_metadata(metadata, dim=8)`：拼接 `type`、`location`、`status`、`time_slot` 生成种子串，通过 `default_rng` 产出可复现的归一化向量，用于演示场景下的稳定向量表示。

#### （2）`MetadataManager`：案件元数据存储与条件筛选

* 使用 `SortedDict` 按 `case_id` 有序维护案件元数据字典，并在 `add_metadata` 时为 `status`（默认 `"未结"`）和 `severity`（默认 `"中"`）设置默认值。
* 提供 `update_metadata`、`get_metadata` 与 `search_by_conditions`；`search_by_conditions` 对传入的 `conditions` 字典做全量键值等值匹配（`all(...)`），未传条件则返回全部案件副本。

#### （3）`SearchAndAnalysis`：组合检索与行为风险评估

* 维护 `case_vectors`（归一化特征向量）与 `metadata`（案件属性快照），支持 `add_case`、`update_case_metadata` 与 `multi_condition_search`。
* `vector_similarity_search(query_vector, candidate_ids=None, top_k=3)`：支持在指定的 `candidate_ids` 子集或全量案件中计算余弦相似度，按降序截取前 `min(top_k, len(valid_ids))` 条并返回 `(case_id, similarity)` 列表。
* `evaluate_behavior_risk(case_id)`：统计目标案件所在区域的未结案件数（`same_location_open`）及同区域同类案件出现次数（`same_type_same_loc`），结合案件状态累加风险分（封顶 `1.0`），映射为 `"高危"`（`>= 0.7`）、`"中危"`（`>= 0.45`）或 `"低危"`，同时输出触发原因列表 `reasons`。

#### （4）`RealTimeAlert` 与 `SystemLogger`：预警生成推送与日志监控

* `RealTimeAlert.generate_alert` 整合案件属性、风险评估结果、可选补充原因与当前时间戳，追加到 `alert_log`；`push_alert` 遍历 `methods` 输出推送记录。
* `SystemLogger` 为 `"CrimeAnalysisSystem"` 独立挂载 UTF-8 文件处理器（默认 `system_log.log`），提供 `log_action` 记录业务操作与 `monitor_performance` 记录耗时（`duration`）及内存指标（`memory_usage`）。

---

### 2. 系统编排与测试流程：`CrimeAnalysisSystem`

* **`add_case`：** 生成或接收向量，分别写入 `SearchAndAnalysis` 与 `MetadataManager`，记录操作日志与 `time.perf_counter()` 耗时。
* **`update_case`：** 同步更新 `MetadataManager` 与 `SearchAndAnalysis` 中的元数据字段，并写入日志。
* **`search_cases`：** 先通过 `multi_condition_search(conditions)` 筛出满足多条件的案件 ID 列表；若传入 `query_vector` 且 `filter_before_vector=True`，则仅在该候选集内做向量 Top-K 排序，实现元数据过滤与语义/特征检索的协同。
* **`analyze_and_alert`：** 查询目标案件元数据并调用 `evaluate_behavior_risk` 计算风险等级；当风险等级达到 `min_risk_level` 门槛时自动生成预警并推送。

在 `test_crime_analysis_system()` 中，录入 4 条跨区域与跨状态案件后，先按 `{"location": "城区A", "status": "未结"}` 过滤并在命中的未结案件中做向量相似度检索，随后对 `"case_1"` 评估风险并触发多渠道预警输出。
<img width="1788" height="95" alt="6af0d18e-f09b-44ee-97fe-8df54295285f" src="https://github.com/user-attachments/assets/89c9a7ca-f2ed-48a0-9baf-ed0beb2369e0" />

---

### 3. 进一步工程化方向

* **接入真实特征/文本编码与持久索引：** 当前 `encode_case_metadata` 适合本地可复现演示，真实业务中可替换为文本/行为编码模型与持久化向量/元数据索引。
* **细化时空与频次规则：** `evaluate_behavior_risk` 目前基于全量同区域/同类计数，若接入时间窗口（如近 24 小时/7 天）与地理围栏，可更准确刻画突发聚集态势。
