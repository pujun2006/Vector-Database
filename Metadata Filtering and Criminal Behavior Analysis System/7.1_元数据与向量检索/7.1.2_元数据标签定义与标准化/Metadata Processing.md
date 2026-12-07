Metadata Processing.py代码围绕**电子书元数据的清洗与标准化**展开，分为 `parse_mixed_dates`（多格式日期解析）和 `clean_and_standardize_metadata`（全字段清洗、枚举校验与特征数值化）两个核心函数。

---

### 1. 整体架构与设计目标

在向量检索或知识库入库前，原始元数据往往格式杂乱（如大小写混用、多风格日期、带货币符号的价格）。这段代码的目标是：

* **保证无副作用：** 通过 `result = df.copy()` 在副本上修改，不破坏原始 `books_df`。
* **统一过滤与展示格式：** 将分类、日期、价格规范为统一标准，避免查询条件因格式不一致漏召回。
* **前置拦截脏数据：** 对未知分类、无法解析的日期或价格主动抛出 `ValueError`，防止错误数据污染索引。
* **兼顾检索与特征编码：** 既保留可读/可过滤的标准字段（如 `category`、`publish_date`、`price`），也生成适合下游模型或打分计算的衍生列（`category_encoded`、`price_normalized`）。

---

### 2. 核心函数逐段解析

#### （1）`parse_mixed_dates`：稳健解析混合日期格式

当一列数据同时包含 `"2022-01-15"`、`"2022/01/16"`、`"2022.01.15"`、`"January 15, 2022"` 时，直接一次性调用 `pd.to_datetime` 在面对不同分隔符或月份写法时容易产生解析偏差或 `NaT`。该函数的处理策略是**分步兜底**：

1. **统一清洗文本：** `date_series.astype(str).str.strip()` 去除首尾空白字符。
2. **按已知格式逐轮匹配：** 遍历 `known_formats`（`%Y-%m-%d`、`%Y/%m/%d`、`%Y.%m.%d`、`%B %d, %Y`、`%b %d, %Y`）。每轮只针对当前仍为 `NaT`（`unparsed_mask`）的行调用 `pd.to_datetime(..., format=fmt, errors="coerce")`，已成功解析的行不会被覆盖。
3. **通用解析兜底：** 若仍有少量未命中预设格式的记录（`still_na`），最后再调用一次不指定 `format` 的 `pd.to_datetime(..., errors="coerce")` 尝试推断。

#### （2）`clean_and_standardize_metadata`：元数据清洗与特征化

该函数按 **5 个步骤**处理数据：

* **步骤 1：分类标签标准化与枚举校验**
* 先做 `.astype(str).str.strip().str.lower()` 消除空格和大小写差异，再通过 `.map(category_map)` 映射到标准枚举值（`"Fiction"`、`"History"`）。
* 若出现映射后为 `NaN` 的值，说明存在未纳入标准词表的分类，直接抛出 `ValueError` 并列出非法原始值。


* **步骤 2：日期标准化**
* 调用 `parse_mixed_dates` 得到 `datetime64[ns]` 序列；若存在解析失败的 `NaT`，抛出 `ValueError`。
* 最终通过 `.dt.strftime("%Y-%m-%d")` 统一为 ISO 日期字符串，方便 JSON 序列化、日志展示或按日期字符串范围过滤。


* **步骤 3：价格提取与数值清洗**
* 使用正则 `r"[^\d.]"` 移除非数字和小数点字符（如 `$`、`USD`、空格），再通过 `pd.to_numeric(..., errors="coerce")` 转为浮点数；转换失败则抛出 `ValueError`。


* **步骤 4：类别整数编码（`category_encoded`）**
* 使用 `LabelEncoder` 将 `"Fiction"`、`"History"` 编码为整数（按字母序通常为 `0`、`1`）。


* **步骤 5：价格归一化（`price_normalized`）**
* 使用 `MinMaxScaler` 将 `price` 缩放到 `[0, 1]` 区间。
* 增加 `len(result) > 1 and not np.isclose(result["price"].max(), result["price"].min())` 判断：当样本不足 2 条或所有书价格相同时，分母为 `0` 会导致缩放异常，因此直接设为 `0.0`。



---

### 3. 示例数据的运行结果推演

输入数据共有 4 条：

| `book_id` | 原始 `category` | 原始 `publish_date` | 原始 `price` |
| --- | --- | --- | --- |
| `1` | `"fiction"` | `"2022-01-15"` | `"$20"` |
| `2` | `"FICTION"` | `"2022/01/16"` | `"20.00 USD"` |
| `3` | `"history"` | `"2022.01.15"` | `"25"` |
| `4` | `"History"` | `"January 15, 2022"` | `"30$"` |

经过处理后：

* `category` 统一为 `"Fiction"`、`"Fiction"`、`"History"`、`"History"`；`category_encoded` 对应为 `0`、`0`、`1`、`1`。
* `publish_date` 统一为 `"2022-01-15"`、`"2022-01-16"`、`"2022-01-15"`、`"2022-01-15"`。
* `price` 变为 `20.0`、`20.0`、`25.0`、`30.0`；最小值 `20.0`、最大值 `30.0`，经 `MinMaxScaler` 后 `price_normalized` 分别为 `0.0`、`0.0`、`0.5`、`1.0`。

<img width="774" height="180" alt="25d51acb-25e5-42df-b25b-1afb46d42556" src="https://github.com/user-attachments/assets/7523198c-2c97-4f7c-b453-1a48302ad713" />

---

### 4. 可继续完善的工程细节

* **多币种场景：** 当前正则去掉了所有非数字/小数点字符，如果未来混入美元和人民币且直接按数值比较或归一化，需要额外保留 `currency` 字段或先做汇率折算。
* **`LabelEncoder` 的映射复用：** 在批处理场景中，如果后续增量数据需要保持与历史批次一致的编码映射，建议将拟合好的 `LabelEncoder` 或固定映射字典单独保存/复用，而不是每次全量重新 `fit_transform`。
* **过滤与排序类型：** 若下游需要做频繁的日期区间比较（如 `publish_date >= "2022-01-15"`），字符串格式在 `YYYY-MM-DD` 下可按字典序比较，但保留一份 `datetime64` 列或在过滤前转换会更直观安全。
