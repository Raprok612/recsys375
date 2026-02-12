import os
import gc
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

# ============================================================
# LTR Candidate Generator (Time-based split)
# - Build candidates for XGBRanker (or any LTR)
# - Candidate sources:
#   1) EASE-lite scores (trained on TRAIN split)
#   2) POP fallback (from TRAIN split)
# - Labels:
#   purchase in VALID split => label=1 else 0
# ============================================================

# -------------------------
# Paths
# -------------------------
TRAIN_PATH = "../data/train.parquet"
OUT_DIR = "../data/ltr"
OUT_CANDIDATES = os.path.join(OUT_DIR, "candidates_time_split.parquet")
OUT_GROUPS = os.path.join(OUT_DIR, "groups_time_split.parquet")
OUT_META = os.path.join(OUT_DIR, "meta_time_split.txt")

# -------------------------
# Time split config
# -------------------------
# Valid window length (days). Purchases in this window are labels.
VALID_DAYS = 7

# Optional: only use recent interactions from TRAIN split (days)
# This reduces noise & speeds up EASE training
TRAIN_RECENT_DAYS = 120

# -------------------------
# Candidate config
# -------------------------
# Total candidates per user (for LTR training)
CAND_PER_USER = 300

# How many from EASE (rest filled by POP)
EASE_CAND = 200

# Popular fallback pool size
POP_POOL = 2000

# -------------------------
# EASE-lite config
# -------------------------
TOP_ITEMS = 5000
LAMBDA = 800.0

# Event weights for building implicit matrix (same spirit as your S9/S15)
W = {"view": 1.0, "cart": 4.0, "purchase": 12.0}

# Time decay for TRAIN split interaction strength (helps candidate quality)
DECAY_DAYS = 14

# ============================================================

def ensure_dir(p: str) -> None:
    Path(p).mkdir(parents=True, exist_ok=True)

def reciprocal_time_decay_weights(event_time: pd.Series, max_time: pd.Timestamp, decay_days: int) -> np.ndarray:
    days_ago = (max_time - event_time).dt.total_seconds().astype("float32") / 86400.0
    tw = np.exp(-days_ago / np.float32(decay_days)).astype("float32")
    return tw

def build_ease_B(X: csr_matrix, lam: float) -> np.ndarray:
    # EASE: B = -P / diag(P), with diag set to 0
    # where P = (X^T X + lam*I)^-1
    G = (X.T @ X).toarray().astype(np.float32)
    diag = np.arange(G.shape[0])
    G[diag, diag] += np.float32(lam)

    P = np.linalg.inv(G).astype(np.float32)
    del G
    gc.collect()

    d = np.diag(P).astype(np.float32)
    B = (-P / d[None, :]).astype(np.float32)
    B[diag, diag] = 0.0
    del P
    gc.collect()
    return B

def main():
    ensure_dir(OUT_DIR)

    df = pd.read_parquet(TRAIN_PATH, columns=["user_id","item_id","event_type","event_time"])
    df["event_time"] = pd.to_datetime(df["event_time"], utc=True)

    # Time split
    max_time = df["event_time"].max()
    valid_start = max_time - pd.Timedelta(days=VALID_DAYS)

    df_valid = df[df["event_time"] >= valid_start].copy()
    df_train = df[df["event_time"] < valid_start].copy()

    # Optional: only keep recent part of TRAIN split
    if TRAIN_RECENT_DAYS is not None and TRAIN_RECENT_DAYS > 0:
        train_cut = valid_start - pd.Timedelta(days=TRAIN_RECENT_DAYS)
        df_train = df_train[df_train["event_time"] >= train_cut].copy()

    # Filter event types
    df_train = df_train[df_train["event_type"].isin(W)].copy()
    df_valid = df_valid[df_valid["event_type"].isin(W)].copy()

    # Labels: purchases in VALID window
    valid_pur = df_valid[df_valid["event_type"] == "purchase"][["user_id","item_id"]].drop_duplicates()
    valid_pur["label"] = 1

    # Valid users: users who have at least one purchase in VALID (for supervised ranking)
    # (You can change this to all users appearing in VALID if you want more negatives.)
    valid_users = valid_pur["user_id"].unique()
    if len(valid_users) == 0:
        raise RuntimeError("No purchase labels in VALID window. Increase VALID_DAYS or check data.")

    # Build implicit strength on TRAIN split (event weight * time decay)
    # Use max_time_train as reference for decay (anchor to end of TRAIN split)
    max_time_train = df_train["event_time"].max()
    df_train["ew"] = df_train["event_type"].map(W).astype("float32")
    df_train["tw"] = reciprocal_time_decay_weights(df_train["event_time"], max_time_train, DECAY_DAYS)
    df_train["fw"] = (df_train["ew"] * df_train["tw"]).astype("float32")

    # POP pool from TRAIN split
    pop_items = (
        df_train.groupby("item_id")["fw"].sum()
        .sort_values(ascending=False)
        .head(POP_POOL)
        .index.to_numpy()
    )

    # Limit to TOP_ITEMS for EASE training
    top_items = (
        df_train.groupby("item_id")["fw"].sum()
        .sort_values(ascending=False)
        .head(TOP_ITEMS)
        .index.to_list()
    )
    top_set = set(top_items)
    df2 = df_train[df_train["item_id"].isin(top_set)].copy()

    # Build user/item maps
    users = df2["user_id"].unique()
    items = np.array(top_items, dtype=object)  # preserve order
    u2i = {u:i for i,u in enumerate(users)}
    it2i = {it:i for i,it in enumerate(items)}
    inv_it = {i:it for it,i in it2i.items()}

    r = df2["user_id"].map(u2i).to_numpy()
    c = df2["item_id"].map(it2i).to_numpy()
    v = df2["fw"].to_numpy()

    X = csr_matrix((v, (r, c)), shape=(len(users), len(items)), dtype=np.float32)

    # Fit EASE
    print(f"[INFO] split: valid_days={VALID_DAYS}, train_recent_days={TRAIN_RECENT_DAYS}")
    print(f"[INFO] TRAIN rows={len(df_train):,} VALID rows={len(df_valid):,}")
    print(f"[INFO] valid_users(with purchase)={len(valid_users):,}")
    print(f"[INFO] EASE matrix: users={len(users):,} items={len(items):,} nnz={X.nnz:,}")

    print("[INFO] fitting EASE...")
    B = build_ease_B(X, LAMBDA)
    print("[INFO] EASE done.")

    # For each valid user, generate candidates:
    # - EASE top EASE_CAND from TOP_ITEMS
    # - fill to CAND_PER_USER using POP_POOL
    # - label=1 if (user,item) purchased in VALID, else 0
    pur_set = set(map(tuple, valid_pur[["user_id","item_id"]].to_numpy()))

    rows = []
    groups = []

    print("[INFO] generating candidates...")
    for u in valid_users:
        cand_items = []

        if u in u2i:
            uid = u2i[u]
            user_vec = X[uid]  # sparse 1 x items
            scores = np.asarray(user_vec @ B).ravel().astype(np.float32)

            # avoid recommending already-interacted items in TRAIN (optional but usually good)
            seen_cols = set(user_vec.indices.tolist())

            # pick top EASE_CAND
            k = min(EASE_CAND, scores.size)
            if k > 0:
                idx = np.argpartition(-scores, k)[:k]
                idx = idx[np.argsort(-scores[idx])]
                for ix in idx.tolist():
                    if ix not in seen_cols:
                        cand_items.append(inv_it[ix])

        # fill with POP
        seen_items = set(cand_items)
        for it in pop_items.tolist():
            if it not in seen_items:
                cand_items.append(it)
                seen_items.add(it)
            if len(cand_items) >= CAND_PER_USER:
                break

        # if still short, pad with top_items
        if len(cand_items) < CAND_PER_USER:
            for it in top_items:
                if it not in seen_items:
                    cand_items.append(it)
                    seen_items.add(it)
                if len(cand_items) >= CAND_PER_USER:
                    break

        cand_items = cand_items[:CAND_PER_USER]
        groups.append((u, len(cand_items)))

        for it in cand_items:
            label = 1 if (u, it) in pur_set else 0
            rows.append((u, it, label))

    cand = pd.DataFrame(rows, columns=["user_id","item_id","label"])
    grp = pd.DataFrame(groups, columns=["user_id","group_size"])

    cand.to_parquet(OUT_CANDIDATES, index=False)
    grp.to_parquet(OUT_GROUPS, index=False)

    with open(OUT_META, "w", encoding="utf-8") as f:
        f.write(f"created_at_utc={datetime.utcnow().isoformat()}Z\n")
        f.write(f"TRAIN_PATH={TRAIN_PATH}\n")
        f.write(f"VALID_DAYS={VALID_DAYS}\n")
        f.write(f"TRAIN_RECENT_DAYS={TRAIN_RECENT_DAYS}\n")
        f.write(f"TOP_ITEMS={TOP_ITEMS}\n")
        f.write(f"LAMBDA={LAMBDA}\n")
        f.write(f"DECAY_DAYS={DECAY_DAYS}\n")
        f.write(f"CAND_PER_USER={CAND_PER_USER}\n")
        f.write(f"EASE_CAND={EASE_CAND}\n")
        f.write(f"POP_POOL={POP_POOL}\n")
        f.write(f"valid_users={len(valid_users)}\n")
        f.write(f"candidates_rows={len(cand)}\n")

    print("[OK] saved:", OUT_CANDIDATES)
    print("[OK] saved:", OUT_GROUPS)
    print("[INFO] candidates rows:", len(cand), "users:", grp.shape[0])
    print("[INFO] label positives:", int(cand["label"].sum()))

if __name__ == "__main__":
    main()
