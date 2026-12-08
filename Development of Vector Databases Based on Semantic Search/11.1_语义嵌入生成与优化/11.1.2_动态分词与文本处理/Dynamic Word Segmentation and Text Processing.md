Dynamic Word Segmentation and Text Processing.py代码实现了一个面向中文的**动态分词与文本预处理类 `DynamicTokenizerPreprocessor**`，核心链路是：**文本清洗 $\rightarrow$ 多模式分词（支持运行时动态增删词汇） $\rightarrow$ 标点与停用词过滤**。与简单的函数脚本相比，它将词库状态封装在对象中，便于在服务运行期间持续维护新词。

---

### 1. 类初始化与词库状态管理（`__init__`、`update_words`、`remove_words`）

* **`__init__`**：接收初始自定义词 `custom_words`、停用词 `stopwords`、分词模式 `mode` 以及是否去标点 `remove_punctuation`。内部维护 `self.stopwords`（转为 `set` 提升查询效率）和 `self._registered_words`（记录已注入 `jieba` 的词汇集合）。
* **`update_words(words, freq=None, tag=None)`**：
* 对每个词先做 `.strip()` 清洗，跳过空字符串。
* 若词不在 `self._registered_words` 中，调用 `jieba.add_word(...)` 动态加入词典并登记；若已存在且传入了 `freq`，则调用 `jieba.suggest_freq(..., tune=True)` 调整词频，影响切分倾向。


* **`remove_words(words)`**：调用 `jieba.del_word(word)` 从词典移除指定词，并同步从 `self._registered_words` 中删除。

---

### 2. 文本清洗与分词引擎（`clean_text`、`_cut_text`）

* **`clean_text(text)`**：
* 空值直接返回 `""`。
* 使用 `unicodedata.normalize("NFKC", text)` 做 Unicode 规范化（例如把全角字符/数字统一为半角形式）。
* 使用 `re.sub(r"\s+", " ", ...).strip()` 将连续空白符折叠为单个空格并去除首尾空白。


* **`_cut_text(text)`**：根据 `self.mode` 切换三种 `jieba` 分词方式：
* `"search"`：调用 `jieba.lcut_for_search(text)`，在精确切分基础上对较长词进一步切分出子词，适合检索场景。
* `"all"`：调用 `jieba.lcut(text, cut_all=True)`，输出所有可能的成词组合（全模式）。
* 默认（`"cut"`）：调用 `jieba.lcut(text, cut_all=False)`，采用精确模式切分。



---

### 3. 词元过滤与主流程（`_is_punctuation_or_space`、`preprocess`、`main`）

* **`_is_punctuation_or_space(token)`**：去除首尾空白后若为空，或词元内所有字符的 Unicode 类别均以 `"P"` 开头（标点符号类别），则判定为标点或空白。
* **`preprocess(text)`**：串联执行 `clean_text` $\rightarrow$ `_cut_text` $\rightarrow$ 逐词过滤空白、标点（当 `remove_punctuation=True` 时）及 `self.stopwords`，最终返回干净的词元列表。
* **`main()` 演示逻辑**：
1. 先用 `["人工智能", "语义搜索", "文档检索"]` 初始化预处理器并输出 `sample_text` 的分词结果（此时“多模态检索”尚未加入词典，可能被拆散）。
2. 调用 `processor.update_words(["多模态检索"])` 在运行时动态扩充新词，再次调用 `preprocess(sample_text)` 即可观察到新词被作为一个整体保留下来。
---
### 4. 运行结果
<img width="806" height="135" alt="3268e8b5-f2d5-48fd-a377-5328b2aa10c9" src="https://github.com/user-attachments/assets/60e766c4-da5b-44f8-ab6e-b1578b164cae" />
