import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

# 模拟电子书元数据
data = {
    "book_id": [1, 2, 3, 4],
    "category": ["fiction", "FICTION", "history", "History"],
    "publish_date": ["2022-01-15", "2022/01/16", "2022.01.15", "January 15, 2022"],
    "price": ["$20", "20.00 USD", "25", "30$"],
}

books_df = pd.DataFrame(data)


def parse_mixed_dates(date_series: pd.Series) -> pd.Series:
    """稳健解析多种常见日期格式的 Series。"""
    cleaned_str = date_series.astype(str).str.strip()
    known_formats = [
        "%Y-%m-%d",
        "%Y/%m/%d",
        "%Y.%m.%d",
        "%B %d, %Y",
        "%b %d, %Y",
    ]

    parsed = pd.Series(pd.NaT, index=date_series.index, dtype="datetime64[ns]")
    for fmt in known_formats:
        unparsed_mask = parsed.isna()
        if not unparsed_mask.any():
            break
        parsed.loc[unparsed_mask] = pd.to_datetime(
            cleaned_str.loc[unparsed_mask],
            format=fmt,
            errors="coerce",
        )

    # 对仍未匹配到的极少数格式尝试通用解析
    still_na = parsed.isna()
    if still_na.any():
        parsed.loc[still_na] = pd.to_datetime(
            cleaned_str.loc[still_na],
            errors="coerce",
        )

    return parsed


def clean_and_standardize_metadata(df: pd.DataFrame) -> pd.DataFrame:
    """
    对电子书元数据执行清洗、格式统一与特征数值化。
    返回新的 DataFrame，不修改原输入。
    """
    result = df.copy()

    # 1. 分类标签标准化（去空格、统一大小写并映射到标准枚举）
    category_map = {
        "fiction": "Fiction",
        "history": "History",
    }
    normalized_cat = (
        result["category"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map(category_map)
    )
    if normalized_cat.isna().any():
        invalid_cats = result.loc[normalized_cat.isna(), "category"].tolist()
        raise ValueError(f"存在未纳入标准字典的分类标签: {invalid_cats}")
    result["category"] = normalized_cat

    # 2. 日期标准化（统一为标准日期/ISO 字符串，便于过滤与序列化）
    parsed_dates = parse_mixed_dates(result["publish_date"])
    if parsed_dates.isna().any():
        bad_dates = result.loc[parsed_dates.isna(), "publish_date"].tolist()
        raise ValueError(f"存在无法解析的发布日期: {bad_dates}")
    result["publish_date"] = parsed_dates.dt.strftime("%Y-%m-%d")

    # 3. 价格提取与数值清洗
    cleaned_price_str = (
        result["price"]
        .astype(str)
        .str.replace(r"[^\d.]", "", regex=True)
        .str.strip()
    )
    result["price"] = pd.to_numeric(cleaned_price_str, errors="coerce")
    if result["price"].isna().any():
        bad_prices = df.loc[result["price"].isna(), "price"].tolist()
        raise ValueError(f"存在无法解析的价格字段: {bad_prices}")

    # 4. 类别编码（仅用于需要数值编码的模型/算法场景）
    label_encoder = LabelEncoder()
    result["category_encoded"] = label_encoder.fit_transform(result["category"])

    # 5. 价格归一化（样本数 >= 2 且存在价格差异时使用 MinMaxScaler）
    if len(result) > 1 and not np.isclose(result["price"].max(), result["price"].min()):
        scaler = MinMaxScaler()
        result["price_normalized"] = scaler.fit_transform(result[["price"]])
    else:
        result["price_normalized"] = 0.0

    return result


if __name__ == "__main__":
    standardized_books_df = clean_and_standardize_metadata(books_df)
    print("标准化后的元数据:")
    print(standardized_books_df.to_string(index=False))
