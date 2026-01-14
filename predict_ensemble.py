from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import load


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", type=str, default="data/features_format1/test_features.csv.gz")
    ap.add_argument("--model-dir", type=str, default="models")
    ap.add_argument("--model", type=str, default="stack", help="rf | xgb | lgb | stack")
    ap.add_argument("--out", type=str, default="prediction.csv")
    args = ap.parse_args()

    model_dir = Path(args.model_dir)
    feat_cols = json.loads((model_dir / "feature_columns.json").read_text(encoding="utf-8"))

    test_df = pd.read_csv(args.test, compression="gzip")
    if "prob" in test_df.columns:
        test_df = test_df.drop(columns=["prob"])

    for c in ["user_id", "merchant_id"]:
        if c not in test_df.columns:
            raise ValueError(f"test_features 缺少列: {c}")

    missing = set(feat_cols) - set(test_df.columns)
    if missing:
        raise ValueError(f"test_features 缺少特征列: {sorted(missing)[:20]} ...")

    X_test = test_df[feat_cols].to_numpy(dtype=np.float32)

    model_path = model_dir / f"{args.model}.joblib"
    model = load(model_path)

    prob = model.predict_proba(X_test)[:, 1]
    sub = pd.DataFrame(
        {
            "user_id": test_df["user_id"].astype(int),
            "merchant_id": test_df["merchant_id"].astype(int),
            "prob": prob.astype(float),
        }
    )
    sub.to_csv(args.out, index=False)
    print(f"[OK] saved -> {args.out} | shape={sub.shape}")


if __name__ == "__main__":
    main()