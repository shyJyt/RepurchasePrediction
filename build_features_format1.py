from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


RAW_DIR = Path("data/data_format1")          # 你现在的数据目录
OUT_DIR = Path("data/features_format1")      # 输出特征目录
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _valid_mmdd(ts: pd.Series) -> pd.Series:
    m = ts // 100
    d = ts % 100
    return (m >= 1) & (m <= 12) & (d >= 1) & (d <= 31)


def _safe_add(acc: pd.DataFrame, part: pd.DataFrame) -> pd.DataFrame:
    """按 index 对齐累加（流式聚合的核心）"""
    if acc is None:
        return part
    return acc.add(part, fill_value=0)


def _merge_minmax(acc: pd.DataFrame, part: pd.DataFrame, how: str) -> pd.DataFrame:
    """
    how: 'min' or 'max'
    acc/part: index=key, columns=['first_ts'] or ['last_ts']
    """
    if acc is None:
        return part
    col = part.columns[0]
    merged = acc.join(part, how="outer", lsuffix="_a", rsuffix="_b")
    if how == "min":
        merged[col] = merged[[f"{col}_a", f"{col}_b"]].min(axis=1)
    else:
        merged[col] = merged[[f"{col}_a", f"{col}_b"]].max(axis=1)
    merged = merged[[col]]
    return merged


def load_base_tables(data_dir: Path):
    user_info_path = data_dir / "user_info.csv"
    if not user_info_path.exists():
        user_info_path = data_dir / "user_info_format1.csv"

    log_path = data_dir / "user_log.csv"
    if not log_path.exists():
        log_path = data_dir / "user_log_format1.csv"

    train = pd.read_csv(data_dir / "train_format1.csv")
    test = pd.read_csv(data_dir / "test_format1.csv")
    user_info = pd.read_csv(user_info_path)

    if "prob" in test.columns:
        test = test.drop(columns=["prob"])

    return train, test, user_info, log_path


def clean_user_info(user_info: pd.DataFrame) -> pd.DataFrame:
    ui = user_info.copy()
    ui["age_range"] = ui["age_range"].fillna(-1).astype("int16")
    ui["gender"] = ui["gender"].fillna(2).astype("int8")  # 描述：2/NULL 为未知
    return ui


def build_features(chunksize: int = 2_000_000, end_ts: int = 1112):
    train, test, user_info, log_path = load_base_tables(RAW_DIR)
    user_info = clean_user_info(user_info)

    # 仅对 train+test 的 user/merchant 范围做过滤（节省聚合量）
    all_users = pd.Index(pd.concat([train["user_id"], test["user_id"]]).unique())
    all_merchants = pd.Index(pd.concat([train["merchant_id"], test["merchant_id"]]).unique())

    # 对“目标 pair”做过滤计算（最关键的节省点）
    pairs = pd.concat([train[["user_id", "merchant_id"]], test[["user_id", "merchant_id"]]], axis=0, ignore_index=True)
    # 构造哈希key，避免 merge：key = user_id * 100000 + merchant_id （100000 > 4995 足够）
    pair_key_set = set((pairs["user_id"].astype("int64") * 100000 + pairs["merchant_id"].astype("int64")).to_numpy())

    usecols = ["user_id", "item_id", "cat_id", "seller_id", "brand_id", "time_stamp", "action_type"]
    dtypes = {
        "user_id": "int32",
        "item_id": "int32",
        "cat_id": "int32",
        "seller_id": "int32",
        "brand_id": "float32",
        "time_stamp": "int32",
        "action_type": "int8",
    }

    # --- 累加器（user / merchant / pair）---
    user_cnt = None
    merch_cnt = None
    pair_cnt = None

    user_first = None
    user_last = None
    merch_first = None
    merch_last = None
    pair_first = None
    pair_last = None

    # 近似“活跃天数”（按天去重后计数；流式会很接近，但严格去重需全量去重集合，代价大）
    user_days = None
    merch_days = None
    pair_days = None

    total_in = 0
    total_used = 0

    print(f"[INFO] reading user_log: {log_path}")
    for i, chunk in enumerate(pd.read_csv(log_path, usecols=usecols, dtype=dtypes, chunksize=chunksize)):
        total_in += len(chunk)

        # 统一字段口径
        chunk = chunk.rename(columns={"seller_id": "merchant_id"})

        # 基本清洗
        chunk = chunk[chunk["action_type"].isin([0, 1, 2, 3])]
        chunk = chunk[_valid_mmdd(chunk["time_stamp"])]
        chunk["brand_id"] = chunk["brand_id"].fillna(-1).astype("int32")

        # 过滤到 train+test 的用户/商家范围（显著减量）
        chunk = chunk[chunk["user_id"].isin(all_users) & chunk["merchant_id"].isin(all_merchants)]
        if chunk.empty:
            continue

        total_used += len(chunk)

        # ---------- user / merchant 全局计数特征 ----------
        # 各 action 计数
        for key_col, acc_name in [("user_id", "user"), ("merchant_id", "merchant")]:
            base = chunk[[key_col, "action_type"]].copy()
            # one-hot 计数
            part = (
                pd.get_dummies(base["action_type"], prefix=f"{acc_name}_act")
                .set_index(base[key_col])
                .groupby(level=0)
                .sum()
            )
            if acc_name == "user":
                user_cnt = _safe_add(user_cnt, part)
            else:
                merch_cnt = _safe_add(merch_cnt, part)

        # first/last time
        u_min = chunk.groupby("user_id")["time_stamp"].min().to_frame("user_first_ts")
        u_max = chunk.groupby("user_id")["time_stamp"].max().to_frame("user_last_ts")
        m_min = chunk.groupby("merchant_id")["time_stamp"].min().to_frame("merchant_first_ts")
        m_max = chunk.groupby("merchant_id")["time_stamp"].max().to_frame("merchant_last_ts")

        user_first = _merge_minmax(user_first, u_min, "min")
        user_last = _merge_minmax(user_last, u_max, "max")
        merch_first = _merge_minmax(merch_first, m_min, "min")
        merch_last = _merge_minmax(merch_last, m_max, "max")

        # 活跃天数（近似）
        u_days_part = chunk[["user_id", "time_stamp"]].drop_duplicates().groupby("user_id").size().to_frame("user_active_days")
        m_days_part = chunk[["merchant_id", "time_stamp"]].drop_duplicates().groupby("merchant_id").size().to_frame("merchant_active_days")
        user_days = _safe_add(user_days, u_days_part)
        merch_days = _safe_add(merch_days, m_days_part)

        # ---------- pair (user, merchant) 特征：只算目标 pair ----------
        key = chunk["user_id"].astype("int64") * 100000 + chunk["merchant_id"].astype("int64")
        chunk_pair = chunk[key.isin(pair_key_set)]
        if not chunk_pair.empty:
            # action counts
            base = chunk_pair[["user_id", "merchant_id", "action_type"]].copy()
            part = pd.get_dummies(base["action_type"], prefix="pair_act")
            part[["user_id", "merchant_id"]] = base[["user_id", "merchant_id"]].to_numpy()
            part = part.groupby(["user_id", "merchant_id"]).sum()
            pair_cnt = _safe_add(pair_cnt, part)

            # first/last
            p_min = chunk_pair.groupby(["user_id", "merchant_id"])["time_stamp"].min().to_frame("pair_first_ts")
            p_max = chunk_pair.groupby(["user_id", "merchant_id"])["time_stamp"].max().to_frame("pair_last_ts")
            pair_first = _merge_minmax(pair_first, p_min, "min")
            pair_last = _merge_minmax(pair_last, p_max, "max")

            # active days (approx)
            p_days_part = (
                chunk_pair[["user_id", "merchant_id", "time_stamp"]]
                .drop_duplicates()
                .groupby(["user_id", "merchant_id"])
                .size()
                .to_frame("pair_active_days")
            )
            pair_days = _safe_add(pair_days, p_days_part)

        if (i + 1) % 5 == 0:
            print(f"[PROGRESS] chunks={i+1}, in={total_in:,}, used={total_used:,}")

    # --- 汇总成特征表 ---
    # user features
    user_feat = (user_cnt if user_cnt is not None else pd.DataFrame()).copy()
    user_feat = user_feat.join(user_first, how="outer").join(user_last, how="outer").join(user_days, how="outer")
    user_feat["user_span"] = user_feat["user_last_ts"] - user_feat["user_first_ts"]
    user_feat["user_recency"] = end_ts - user_feat["user_last_ts"]

    # merchant features
    merch_feat = (merch_cnt if merch_cnt is not None else pd.DataFrame()).copy()
    merch_feat = merch_feat.join(merch_first, how="outer").join(merch_last, how="outer").join(merch_days, how="outer")
    merch_feat["merchant_span"] = merch_feat["merchant_last_ts"] - merch_feat["merchant_first_ts"]
    merch_feat["merchant_recency"] = end_ts - merch_feat["merchant_last_ts"]

    # pair features
    pair_feat = (pair_cnt if pair_cnt is not None else pd.DataFrame()).copy()
    pair_feat = pair_feat.join(pair_first, how="outer").join(pair_last, how="outer").join(pair_days, how="outer")
    pair_feat["pair_span"] = pair_feat["pair_last_ts"] - pair_feat["pair_first_ts"]
    pair_feat["pair_recency"] = end_ts - pair_feat["pair_last_ts"]

    # 统一缺失填充（计数类 -> 0，时间类 -> -1）
    def _fill(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        for c in out.columns:
            if out[c].dtype.kind in "fi":
                # time 特征里可能是 NaN
                if c.endswith("_ts"):
                    out[c] = out[c].fillna(-1).astype("int32")
                else:
                    out[c] = out[c].fillna(0)
        return out

    user_feat = _fill(user_feat)
    merch_feat = _fill(merch_feat)
    pair_feat = _fill(pair_feat)

    # 派生比率特征（避免除零）
    def add_ratios(prefix: str, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        c0 = f"{prefix}_act_0"
        c1 = f"{prefix}_act_1"
        c2 = f"{prefix}_act_2"
        c3 = f"{prefix}_act_3"
        for c in [c0, c1, c2, c3]:
            if c not in out.columns:
                out[c] = 0.0
        denom = out[c0] + out[c1] + out[c2] + out[c3] + 1e-6
        out[f"{prefix}_buy_ratio"] = out[c2] / denom
        out[f"{prefix}_click_ratio"] = out[c0] / denom
        return out

    user_feat = add_ratios("user", user_feat)
    merch_feat = add_ratios("merchant", merch_feat)
    pair_feat = add_ratios("pair", pair_feat)

    # --- 组装 train/test 训练矩阵 ---
    ui = user_info.set_index("user_id")

    def assemble(base_df: pd.DataFrame) -> pd.DataFrame:
        df = base_df.copy()
        df = df.join(ui, on="user_id", how="left")
        df = df.join(user_feat, on="user_id", how="left")
        df = df.join(merch_feat, on="merchant_id", how="left")
        # pair_feat 是 MultiIndex
        df = df.join(pair_feat, on=["user_id", "merchant_id"], how="left")
        return df

    train_X = assemble(train)
    test_X = assemble(test)

    # 最后缺失：计数/比率置 0，画像缺失按未知编码
    train_X["age_range"] = train_X["age_range"].fillna(-1).astype("int16")
    train_X["gender"] = train_X["gender"].fillna(2).astype("int8")
    test_X["age_range"] = test_X["age_range"].fillna(-1).astype("int16")
    test_X["gender"] = test_X["gender"].fillna(2).astype("int8")

    # 其余数值列缺失填 0
    num_cols = [c for c in train_X.columns if c not in ["label"]]
    train_X[num_cols] = train_X[num_cols].fillna(0)
    test_X[num_cols] = test_X[num_cols].fillna(0)

    # 输出（csv.gz 通用）
    train_out = OUT_DIR / "train_features.csv.gz"
    test_out = OUT_DIR / "test_features.csv.gz"
    train_X.to_csv(train_out, index=False, compression="gzip")
    test_X.to_csv(test_out, index=False, compression="gzip")

    print(f"[OK] train features -> {train_out} | shape={train_X.shape}")
    print(f"[OK] test  features -> {test_out}  | shape={test_X.shape}")
    print(f"[INFO] used_log_rows={total_used:,} / total_log_rows={total_in:,}")


if __name__ == "__main__":
    build_features(chunksize=2_000_000, end_ts=1112)