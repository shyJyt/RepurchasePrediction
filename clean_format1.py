from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


RAW_DIR = Path("data/data_format1")
OUT_DIR = Path("data/data_format1_clean")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def clean_user_info() -> pd.DataFrame:
    p = RAW_DIR / "user_info.csv"
    if not p.exists():
        p = RAW_DIR / "user_info_format1.csv"

    df = pd.read_csv(p)
    # age_range: NaN -> -1
    df["age_range"] = df["age_range"].fillna(-1).astype("int16")
    # gender: 2/NaN 均视为未知（按描述）
    df["gender"] = df["gender"].fillna(2).astype("int8")

    df.to_csv(OUT_DIR / "user_info.csv", index=False)
    print(f"[OK] user_info cleaned -> {OUT_DIR / 'user_info.csv'} | shape={df.shape}")
    return df


def clean_train_test() -> tuple[pd.DataFrame, pd.DataFrame]:
    train = pd.read_csv(RAW_DIR / "train_format1.csv")
    test = pd.read_csv(RAW_DIR / "test_format1.csv")

    # test 里 prob 全 NaN：删除
    if "prob" in test.columns:
        test = test.drop(columns=["prob"])

    # 基本类型收敛
    train["user_id"] = train["user_id"].astype("int32")
    train["merchant_id"] = train["merchant_id"].astype("int32")
    train["label"] = train["label"].astype("int8")

    test["user_id"] = test["user_id"].astype("int32")
    test["merchant_id"] = test["merchant_id"].astype("int32")

    # 保险：检查重复
    dup_train = int(train.duplicated(["user_id", "merchant_id"]).sum())
    dup_test = int(test.duplicated(["user_id", "merchant_id"]).sum())
    if dup_train or dup_test:
        print(f"[WARN] duplicates found: train={dup_train}, test={dup_test}")

    train.to_csv(OUT_DIR / "train_format1.csv", index=False)
    test.to_csv(OUT_DIR / "test_format1.csv", index=False)
    print(f"[OK] train cleaned -> {OUT_DIR / 'train_format1.csv'} | shape={train.shape}")
    print(f"[OK] test  cleaned -> {OUT_DIR / 'test_format1.csv'}  | shape={test.shape}")
    return train, test


def _valid_mmdd(ts: pd.Series) -> pd.Series:
    # ts 是 int(mmdd)
    m = ts // 100
    d = ts % 100
    return (m >= 1) & (m <= 12) & (d >= 1) & (d <= 31)


def clean_user_log(chunksize: int = 2_000_000) -> None:
    p = RAW_DIR / "user_log.csv"
    if not p.exists():
        p = RAW_DIR / "user_log_format1.csv"

    out_path = OUT_DIR / "user_log.csv"

    usecols = ["user_id", "item_id", "cat_id", "seller_id", "brand_id", "time_stamp", "action_type"]
    dtypes = {
        "user_id": "int32",
        "item_id": "int32",
        "cat_id": "int32",
        "seller_id": "int32",
        "brand_id": "float32",   # 有 NaN
        "time_stamp": "int32",
        "action_type": "int8",
    }

    total_in = 0
    total_out = 0
    dropped_action = 0
    dropped_time = 0
    brand_missing = 0

    first = True
    for i, chunk in enumerate(pd.read_csv(p, usecols=usecols, dtype=dtypes, chunksize=chunksize)):
        total_in += len(chunk)

        # 统一字段名
        chunk = chunk.rename(columns={"seller_id": "merchant_id"})

        # brand_id 缺失 -> -1
        brand_missing += int(chunk["brand_id"].isna().sum())
        chunk["brand_id"] = chunk["brand_id"].fillna(-1).astype("int32")

        # action_type 合法性
        ok_action = chunk["action_type"].isin([0, 1, 2, 3])
        dropped_action += int((~ok_action).sum())
        chunk = chunk.loc[ok_action]

        # time_stamp 合法性（mmdd）
        ok_time = _valid_mmdd(chunk["time_stamp"])
        dropped_time += int((~ok_time).sum())
        chunk = chunk.loc[ok_time]

        total_out += len(chunk)

        # 追加写出（CSV 体积大但通用；后续可改 parquet）
        chunk.to_csv(out_path, index=False, mode="w" if first else "a", header=first)
        first = False

        if (i + 1) % 5 == 0:
            print(f"[PROGRESS] chunks={i+1}, in={total_in:,}, out={total_out:,}")

    print("\n=== [CLEAN SUMMARY] user_log ===")
    print(f"input rows:  {total_in:,}")
    print(f"output rows: {total_out:,}")
    print(f"brand_id missing filled: {brand_missing:,}")
    print(f"dropped by invalid action_type: {dropped_action:,}")
    print(f"dropped by invalid time_stamp:  {dropped_time:,}")
    print(f"[OK] user_log cleaned -> {out_path}")


def main():
    clean_user_info()
    clean_train_test()
    clean_user_log(chunksize=2_000_000)


if __name__ == "__main__":
    main()