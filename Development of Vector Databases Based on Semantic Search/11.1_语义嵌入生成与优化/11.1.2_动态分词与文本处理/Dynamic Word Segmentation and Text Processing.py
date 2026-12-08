import re
import unicodedata
from typing import Iterable, List, Optional, Set
import jieba


class DynamicTokenizerPreprocessor:
    """支持动态词典更新、多模式分词与文本清洗的中文预处理器。"""

    def __init__(
        self,
        custom_words: Optional[Iterable[str]] = None,
        stopwords: Optional[Iterable[str]] = None,
        mode: str = "cut",
        remove_punctuation: bool = True,
    ) -> None:
        self.mode = mode
        self.remove_punctuation = remove_punctuation
        self.stopwords: Set[str] = set(stopwords) if stopwords else set()
        self._registered_words: Set[str] = set()

        if custom_words:
            self.update_words(custom_words)

    def update_words(self, words: Iterable[str], freq: Optional[int] = None, tag: Optional[str] = None) -> None:
        """动态新增或更新自定义词典词汇，避免重复写入全局词典。"""
        for raw_word in words:
            word = raw_word.strip()
            if not word:
                continue
            if word not in self._registered_words:
                jieba.add_word(word, freq=freq, tag=tag)
                self._registered_words.add(word)
            elif freq is not None:
                jieba.suggest_freq(word, tune=True)

    def remove_words(self, words: Iterable[str]) -> None:
        """动态移除已注册的自定义词（通过删除词条并刷新词频实现）。"""
        for raw_word in words:
            word = raw_word.strip()
            if word in self._registered_words:
                jieba.del_word(word)
                self._registered_words.remove(word)

    @staticmethod
    def clean_text(text: str) -> str:
        """基础文本清洗：Unicode 标准化、合并多余空白。"""
        if not text:
            return ""
        normalized = unicodedata.normalize("NFKC", text)
        return re.sub(r"\s+", " ", normalized).strip()

    def _cut_text(self, text: str) -> List[str]:
        """根据指定模式执行分词。"""
        if self.mode == "search":
            return jieba.lcut_for_search(text)
        if self.mode == "all":
            return jieba.lcut(text, cut_all=True)
        return jieba.lcut(text, cut_all=False)

    @staticmethod
    def _is_punctuation_or_space(token: str) -> bool:
        """判断词元是否为空白或纯标点符号。"""
        stripped = token.strip()
        if not stripped:
            return True
        return all(unicodedata.category(ch).startswith("P") for ch in stripped)

    def preprocess(self, text: str) -> List[str]:
        """执行完整预处理：文本清洗 -> 分词 -> 过滤标点与停用词。"""
        cleaned = self.clean_text(text)
        if not cleaned:
            return []

        tokens = self._cut_text(cleaned)
        result: List[str] = []

        for token in tokens:
            token = token.strip()
            if not token:
                continue
            if self.remove_punctuation and self._is_punctuation_or_space(token):
                continue
            if token in self.stopwords:
                continue
            result.append(token)

        return result


def main() -> None:
    sample_text = "  随着人工智能的发展，语义搜索与多模态检索在文档检索中的应用越来越广泛。  "
    stopwords = {"的", "在", "中", "与", "越来越"}

    # 1. 初始仅加载部分词典
    processor = DynamicTokenizerPreprocessor(
        custom_words=["人工智能", "语义搜索", "文档检索"],
        stopwords=stopwords,
        mode="cut",
        remove_punctuation=True,
    )
    print("初始分词结果:")
    print(processor.preprocess(sample_text))

    # 2. 运行时动态扩充新词（如“多模态检索”）并再次处理
    processor.update_words(["多模态检索"])
    print("\n动态新增“多模态检索”后的分词结果:")
    print(processor.preprocess(sample_text))


if __name__ == "__main__":
    main()
