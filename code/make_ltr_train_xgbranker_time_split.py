import os
from pathlib import Path
import numpy as np
import pandas as pd

from xgboost import XGBRanker

# ============================================================
# LTR Step3: Train XGBRanker (time-split)
# Input:
#   - ../data/ltr/features_time_split.parquet
# Output:
#   - ../models/xgb_ranker_time_split.json
#
# Notes:
# - group = per user (query group)
# - label = purchase in VALID window (from Step1)
# - features are TRAIN-only aggregates (from Step2)
# ============================================================

FEAT_PATH = "../data/ltr/features_time_split.parquet"
OUT_DIR = "../models"
OUT_MODEL = os.path.join(OUT_DIR, "xgb_ranker_time_split.json")

# Feature columns (exclude identifiers/label)
DROP_COLS = {"user_id", "item_id", "label"}

# XGBRanker params (safe starting point)
PARAMS = dict(
    n_estimators=800,
    learning_rate=0.05,
    max_depth=6,
    min_child_weight=20,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    reg_alpha=0.0,
    gamma=0.0,
    objective="rank:ndcg",
    eval_metric="ndcg@10",
    tree_method="hist",
    random_state=42,
)

def ensure_dir(p: str) -> None:
    Path(p).mkdir(parents=True, exist_ok=True)

def ndcg_at_k(labels, scores, k=10):
    # simple per-user ndcg@k (binary relevance)
    order = np.argsort(-scores)
    labels = labels[order][:k]
    gains = (2**labels - 1).astype(np.float32)
    discounts = 1.0 / np.log2(np.arange(2, len(labels) + 2))
    dcg = float((gains * discounts).sum())

    # ideal dcg
    ideal = np.sort(labels)[::-1]
    gains_i = (2**ideal - 1).astype(np.float32)
    idcg = float((gains_i * discounts).sum())
    return dcg / idcg if idcg > 0 else 0.0

def main():
    ensure_dir(OUT_DIR)

    df = pd.read_parquet(FEAT_PATH)
    if not {"user_id","item_id","label"}.issubset(df.columns):
        raise ValueError("features file must include user_id, item_id, label")

    # group sizes per user (must be contiguous)
    # Ensure sorted by user_id so groups align
    df = df.sort_values(["user_id", "item_id"]).reset_index(drop=True)

    groups = df.groupby("user_id", sort=False).size().to_numpy()

    y = df["label"].astype(np.int32).to_numpy()

    feat_cols = [c for c in df.columns if c not in DROP_COLS]
    X = df[feat_cols].to_numpy(dtype=np.float32)

    print("[INFO] training rows:", len(df), "users(groups):", len(groups))
    print("[INFO] positives:", int(y.sum()))
    print("[INFO] num_features:", len(feat_cols))
    print("[INFO] feature_cols:", feat_cols)

    # Train (no separate eval set here; Step1 already defines labels on VALID window,
    # but this dataset includes both positives and negatives within those queries.
    model = XGBRanker(**PARAMS)
    model.fit(X, y, group=groups, verbose=True)

    model.save_model(OUT_MODEL)
    print("[OK] saved:", OUT_MODEL)

    # quick sanity check: average NDCG@10 over training queries (not a true validation)
    # but helps detect broken pipeline.
    scores = model.predict(X)
    start = 0
    ndcgs = []
    for g in groups:
        end = start + g
        ndcgs.append(ndcg_at_k(y[start:end], scores[start:end], k=10))
        start = end
    print("[INFO] train_avg_ndcg@10:", float(np.mean(ndcgs)))
    print("[INFO] Step3 completed")

if __name__ == "__main__":
    main()
