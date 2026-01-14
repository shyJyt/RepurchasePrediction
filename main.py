import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

def _read_csv_if_exists(path: Path, **kwargs) -> pd.DataFrame | None:
    if path.exists():
        print(f"[OK] 读取: {path}")
        return pd.read_csv(path, **kwargs)
    return None

def load_data_format1(base_dir: str | Path = "data_format1"):
    """
    尝试读取 data_format1 下常见的四个文件：
    - user_info.csv / user_info_format1.csv
    - user_log.csv / user_log_format1.csv
    - train_format1.csv
    - test_format1.csv
    """
    base_dir = Path(base_dir)

    candidates = {
        "user_info": ["user_info.csv", "user_info_format1.csv"],
        "user_log": ["user_log.csv", "user_log_format1.csv"],
        "train": ["train_format1.csv"],
        "test": ["test_format1.csv"],
    }

    data = {}
    for k, names in candidates.items():
        df = None
        for name in names:
            df = _read_csv_if_exists(base_dir / name)
            if df is not None:
                break
        if df is None:
            print(f"[WARN] 未找到 {k}，已尝试: {names} (目录: {base_dir})")
        data[k] = df

    return data

def dataset_overview(name: str, df: pd.DataFrame, head_n: int = 5):
    print("\n" + "=" * 80)
    print(f"[{name}] shape = {df.shape}")
    print("- columns:", list(df.columns))
    print("- dtypes:")
    print(df.dtypes)
    print("- missing (top 20):")
    miss = df.isna().sum().sort_values(ascending=False).head(20)
    print(miss[miss > 0] if (miss > 0).any() else "  (无缺失)")
    print("- head:")
    print(df.head(head_n))

    # 针对训练集的 label 分布
    if "label" in df.columns:
        print("- label value_counts(dropna=False):")
        print(df["label"].value_counts(dropna=False))

def main():
    data = load_data_format1("data/data_format1")

    for name, df in data.items():
        if df is not None:
            dataset_overview(name, df)

if __name__ == "__main__":
    main()