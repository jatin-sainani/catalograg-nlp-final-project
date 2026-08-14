import pandas as pd

RAW_COLUMNS = ["id", "locale", "title", "price", "brand", "color", "size", "model", "material", "author", "desc"]


def load_raw_products(csv_path: str, locale: str, chunksize: int = 300_000) -> pd.DataFrame:
    """Amazon-M2 `products_train.csv` is ~560MB / 1.5M rows across 6 locales.
    Stream it in chunks and keep only the target locale to avoid holding the
    full multilingual file in memory."""
    parts = []
    for chunk in pd.read_csv(csv_path, usecols=RAW_COLUMNS, chunksize=chunksize, low_memory=False):
        parts.append(chunk[chunk["locale"] == locale])
    df = pd.concat(parts, ignore_index=True)
    return df
