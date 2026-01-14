from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import dump
from sklearn.base import clone

from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score


def optional_import_xgb():
    try:
        from xgboost import XGBClassifier  # type: ignore
        return XGBClassifier
    except Exception as e:
        raise RuntimeError(
            "未检测到 xgboost，请先安装：pip install xgboost"
        ) from e


def optional_import_lgb():
    try:
        from lightgbm import LGBMClassifier  # type: ignore
        return LGBMClassifier
    except Exception as e:
        raise RuntimeError(
            "未检测到 lightgbm，请先安装：pip install lightgbm"
        ) from e


def load_features(train_path: Path, test_path: Path):
    train_df = pd.read_csv(train_path, compression="gzip")
    test_df = pd.read_csv(test_path, compression="gzip")

    required = {"user_id", "merchant_id", "label"}
    missing = required - set(train_df.columns)
    if missing:
        raise ValueError(f"train_features 缺少列: {missing}")

    # 丢掉可能存在的 prob（一般不会在特征里）
    if "prob" in test_df.columns:
        test_df = test_df.drop(columns=["prob"])

    # 特征列：去掉 id 与 label
    drop_cols = ["label"]
    id_cols = ["user_id", "merchant_id"]
    feat_cols = [c for c in train_df.columns if c not in drop_cols + id_cols]

    # 对齐列（确保 train/test 一致）
    test_missing = set(feat_cols) - set(test_df.columns)
    if test_missing:
        raise ValueError(f"test_features 缺少特征列: {sorted(test_missing)[:20]} ...")

    X = train_df[feat_cols].to_numpy(dtype=np.float32)
    y = train_df["label"].to_numpy(dtype=np.int8)
    X_test = test_df[feat_cols].to_numpy(dtype=np.float32)

    meta_train = train_df[id_cols + ["label"]].copy()
    meta_test = test_df[id_cols].copy()
    return X, y, X_test, feat_cols, meta_train, meta_test


def make_models(seed: int = 42):
    XGBClassifier = optional_import_xgb()
    LGBMClassifier = optional_import_lgb()

    rf = RandomForestClassifier(
        n_estimators=500,
        max_depth=None,
        min_samples_leaf=1,
        n_jobs=-1,
        random_state=seed,
        class_weight="balanced_subsample",
    )

    xgb = XGBClassifier(
        n_estimators=800,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        reg_alpha=0.0,
        objective="binary:logistic",
        eval_metric="auc",
        n_jobs=-1,
        random_state=seed,
        tree_method="hist",
    )

    lgb = LGBMClassifier(
        n_estimators=2000,
        learning_rate=0.03,
        num_leaves=63,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        random_state=seed,
        n_jobs=-1,
    )

    stack = StackingClassifier(
        estimators=[("rf", rf), ("xgb", xgb), ("lgb", lgb)],
        final_estimator=LogisticRegression(max_iter=2000, n_jobs=-1),
        stack_method="predict_proba",
        passthrough=False,
        cv=3,
        n_jobs=-1,
    )

    return {"rf": rf, "xgb": xgb, "lgb": lgb, "stack": stack}


def cv_auc(model, X: np.ndarray, y: np.ndarray, seed: int = 42, n_splits: int = 5):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = np.zeros(len(y), dtype=np.float64)

    for fold, (tr, va) in enumerate(skf.split(X, y), 1):
        model_fold = clone(model)
        model_fold.fit(X[tr], y[tr])
        p = model_fold.predict_proba(X[va])[:, 1]
        oof[va] = p
        auc = roc_auc_score(y[va], p)
        print(f"  fold {fold}: AUC={auc:.6f}")

    auc_all = roc_auc_score(y, oof)
    print(f"  OOF AUC={auc_all:.6f}")
    return auc_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=str, default="data/features_format1/train_features.csv.gz")
    ap.add_argument("--test", type=str, default="data/features_format1/test_features.csv.gz")
    ap.add_argument("--outdir", type=str, default="models")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cv", type=int, default=5)
    ap.add_argument("--train-models", type=str, default="rf,xgb,lgb,stack",
                    help="逗号分隔：rf,xgb,lgb,stack")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    X, y, X_test, feat_cols, meta_train, meta_test = load_features(Path(args.train), Path(args.test))

    # 保存特征列，保证推理一致
    (outdir / "feature_columns.json").write_text(json.dumps(feat_cols, ensure_ascii=False, indent=2), encoding="utf-8")

    models = make_models(seed=args.seed)
    want = [s.strip() for s in args.train_models.split(",") if s.strip()]
    for name in want:
        if name not in models:
            raise ValueError(f"未知模型: {name}，可选 {list(models.keys())}")

    results = {}
    for name in want:
        print(f"\n=== Training & CV: {name} ===")
        model = models[name]
        auc = cv_auc(model, X, y, seed=args.seed, n_splits=args.cv)
        results[name] = float(auc)

        print(f"\n=== Fit full data & save: {name} ===")
        model.fit(X, y)
        dump(model, outdir / f"{name}.joblib")

    (outdir / "cv_results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n[OK] saved models to:", outdir)
    print("[OK] cv results:", results)


if __name__ == "__main__":
    main()