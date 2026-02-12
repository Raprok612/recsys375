import os
import gc
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from xgboost import XGBRanker

# ============================================================
# LTR Step4: Build submission (S19)
# - Candidate: EASE-lite (train_recent_days) + POP fallback
# - Features: same as Step2 (TRAIN-only aggregates, recent window)
# - Rank: XGBRanker model from Step3
# - Output: submission CSV (user_id, item_id) with top10 per user
# ============================================================

TRAIN_PATH = "../data/train.parquet"
SUB_PATH   = "../data/sample_submission.csv"

MODEL_PATH = "../models/xgb_ranker_time_split.json"
OUT_DIR    = "../results"
OUT_SUBMIT = os.path.join(OUT_DIR, "submit_20260205_S19_LTR_xgbranker_timesplit.csv")

LOG_META   = os.path.join(OUT_DIR, "submit_20260205_S19_LTR_xgbranker_timesplit.meta.txt")

# --- must match Step1/2 philosophy ---
VALID_DAYS = 7                 # used only for defining train_end boundary (time-safe features)
TRAIN_RECENT_DAYS = 120        # features/candidates window

# candidates
CAND_PER_USER = 300
EASE_CAND = 200
POP_POOL = 2000

# EASE-lite
TOP_ITEMS = 5000
LAMBDA = 800.0

W = {"view": 1.0, "cart": 4.0, "purchase": 12.0}
DECAY_DAYS = 14

def ensure_dir(p: str) -> None:
    Path(p).mkdir(parents=True, exist_ok=True)

def time_decay(event_time: pd.Series, anchor: pd.Timestamp, decay_days: int) -> np.ndarray:
    days_ago = (anchor - event_time).dt.total_seconds().astype("float32") / 86400.0
    return np.exp(-days_ago / np.float32(decay_days)).astype("float32"), days_ago

def build_ease_B(X: csr_matrix, lam: float) -> np.ndarray:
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

def build_features_from_train(df_train: pd.DataFrame, cand: pd.DataFrame, train_anchor: pd.Timestamp) -> pd.DataFrame:
    # df_train must already include fw, days_ago, event_type filtered

    # (user,item)
    ui_fw_sum = df_train.groupby(["user_id","item_id"], sort=False)["fw"].sum().rename("ui_fw_sum")
    ui_last_days = df_train.groupby(["user_id","item_id"], sort=False)["days_ago"].min().rename("ui_last_days_ago")

    ui_type_cnt = (
        df_train.pivot_table(index=["user_id","item_id"], columns="event_type",
                             values="fw", aggfunc="size", fill_value=0)
        .astype("int32")
    )
    for k in ["view","cart","purchase"]:
        if k not in ui_type_cnt.columns:
            ui_type_cnt[k] = 0
    ui_type_cnt = ui_type_cnt[["view","cart","purchase"]]
    ui_type_cnt.columns = ["ui_cnt_view","ui_cnt_cart","ui_cnt_purchase"]
    ui = pd.concat([ui_fw_sum, ui_last_days, ui_type_cnt], axis=1).reset_index()

    # user
    u_fw_sum = df_train.groupby("user_id", sort=False)["fw"].sum().rename("u_fw_sum")
    u_type_cnt = (
        df_train.pivot_table(index="user_id", columns="event_type",
                             values="fw", aggfunc="size", fill_value=0)
        .astype("int32")
    )
    for k in ["view","cart","purchase"]:
        if k not in u_type_cnt.columns:
            u_type_cnt[k] = 0
    u_type_cnt = u_type_cnt[["view","cart","purchase"]]
    u_type_cnt.columns = ["u_cnt_view","u_cnt_cart","u_cnt_purchase"]
    u = pd.concat([u_fw_sum, u_type_cnt], axis=1).reset_index()

    # item
    i_fw_sum = df_train.groupby("item_id", sort=False)["fw"].sum().rename("i_fw_sum")
    i_type_cnt = (
        df_train.pivot_table(index="item_id", columns="event_type",
                             values="fw", aggfunc="size", fill_value=0)
        .astype("int32")
    )
    for k in ["view","cart","purchase"]:
        if k not in i_type_cnt.columns:
            i_type_cnt[k] = 0
    i_type_cnt = i_type_cnt[["view","cart","purchase"]]
    i_type_cnt.columns = ["i_cnt_view","i_cnt_cart","i_cnt_purchase"]
    i_user_nunique = df_train.groupby("item_id", sort=False)["user_id"].nunique().astype("int32").rename("i_user_nunique")
    it = pd.concat([i_fw_sum, i_type_cnt, i_user_nunique], axis=1).reset_index()

    feat = cand.merge(ui, on=["user_id","item_id"], how="left")
    feat = feat.merge(u, on="user_id", how="left")
    feat = feat.merge(it, on="item_id", how="left")

    fill0 = [
        "ui_fw_sum","u_fw_sum","i_fw_sum",
        "ui_cnt_view","ui_cnt_cart","ui_cnt_purchase",
        "u_cnt_view","u_cnt_cart","u_cnt_purchase",
        "i_cnt_view","i_cnt_cart","i_cnt_purchase",
        "i_user_nunique"
    ]
    for c in fill0:
        feat[c] = feat[c].fillna(0)

    feat["ui_last_days_ago"] = feat["ui_last_days_ago"].fillna(9999.0).astype("float32")
    return feat

def main():
    ensure_dir(OUT_DIR)

    # Load data
    df = pd.read_parquet(TRAIN_PATH, columns=["user_id","item_id","event_type","event_time"])
    df["event_time"] = pd.to_datetime(df["event_time"], utc=True)

    # Define "train_end" boundary time-safe (like Step1/2):
    # Features/candidates use events strictly before (max_time - VALID_DAYS).
    max_time = df["event_time"].max()
    train_end = max_time - pd.Timedelta(days=VALID_DAYS)

    df_train = df[df["event_time"] < train_end].copy()

    # Apply recent window on TRAIN
    train_cut = train_end - pd.Timedelta(days=TRAIN_RECENT_DAYS)
    df_train = df_train[df_train["event_time"] >= train_cut].copy()

    df_train = df_train[df_train["event_type"].isin(W)].copy()

    # weights
    df_train["ew"] = df_train["event_type"].map(W).astype("float32")
    tw, days_ago = time_decay(df_train["event_time"], train_end, DECAY_DAYS)
    df_train["tw"] = tw
    df_train["days_ago"] = days_ago.astype("float32")
    df_train["fw"] = (df_train["ew"] * df_train["tw"]).astype("float32")

    # POP
    pop_items = (
        df_train.groupby("item_id")["fw"].sum()
        .sort_values(ascending=False)
        .head(POP_POOL)
        .index.to_numpy()
    )

    # EASE top items
    top_items = (
        df_train.groupby("item_id")["fw"].sum()
        .sort_values(ascending=False)
        .head(TOP_ITEMS)
        .index.to_list()
    )
    top_set = set(top_items)
    df2 = df_train[df_train["item_id"].isin(top_set)].copy()

    # Build maps
    users = df2["user_id"].unique()
    items = np.array(top_items, dtype=object)
    u2i = {u:i for i,u in enumerate(users)}
    it2i = {it:i for i,it in enumerate(items)}
    inv_it = {i:it for it,i in it2i.items()}

    r = df2["user_id"].map(u2i).to_numpy()
    c = df2["item_id"].map(it2i).to_numpy()
    v = df2["fw"].to_numpy()
    X = csr_matrix((v, (r, c)), shape=(len(users), len(items)), dtype=np.float32)

    print(f"[INFO] train_end={train_end.isoformat()} recent_days={TRAIN_RECENT_DAYS} valid_days={VALID_DAYS}")
    print(f"[INFO] EASE matrix: users={len(users):,} items={len(items):,} nnz={X.nnz:,}")
    print("[INFO] fitting EASE...")
    B = build_ease_B(X, LAMBDA)
    print("[INFO] EASE done.")

    # Load submission users
    sub_users = pd.read_csv(SUB_PATH, usecols=["user_id"])["user_id"].unique()

    # Generate candidates for submission users
    cand_rows = []
    print("[INFO] generating candidates for submission users...")
    for u in sub_users:
        cand_items = []

        if u in u2i:
            uid = u2i[u]
            user_vec = X[uid]
            scores = np.asarray(user_vec @ B).ravel().astype(np.float32)

            seen_cols = set(user_vec.indices.tolist())
            k = min(EASE_CAND, scores.size)
            if k > 0:
                idx = np.argpartition(-scores, k)[:k]
                idx = idx[np.argsort(-scores[idx])]
                for ix in idx.tolist():
                    if ix not in seen_cols:
                        cand_items.append(inv_it[ix])

        seen_items = set(cand_items)
        for it in pop_items.tolist():
            if it not in seen_items:
                cand_items.append(it)
                seen_items.add(it)
            if len(cand_items) >= CAND_PER_USER:
                break

        if len(cand_items) < CAND_PER_USER:
            for it in top_items:
                if it not in seen_items:
                    cand_items.append(it)
                    seen_items.add(it)
                if len(cand_items) >= CAND_PER_USER:
                    break

        cand_items = cand_items[:CAND_PER_USER]
        for it in cand_items:
            cand_rows.append((u, it))

    cand = pd.DataFrame(cand_rows, columns=["user_id","item_id"])
    print("[INFO] candidates rows:", len(cand), "users:", cand["user_id"].nunique())

    # Build features (train-safe)
    feat = build_features_from_train(df_train, cand, train_end)

    # Load model
    model = XGBRanker()
    model.load_model(MODEL_PATH)

    feat_cols = [
        "ui_fw_sum","ui_last_days_ago","ui_cnt_view","ui_cnt_cart","ui_cnt_purchase",
        "u_fw_sum","u_cnt_view","u_cnt_cart","u_cnt_purchase",
        "i_fw_sum","i_cnt_view","i_cnt_cart","i_cnt_purchase","i_user_nunique"
    ]
    Xf = feat[feat_cols].to_numpy(dtype=np.float32)

    print("[INFO] scoring with XGBRanker...")
    scores = model.predict(Xf).astype(np.float32)
    feat["score"] = scores

    # Top10 per user
    print("[INFO] selecting top10 per user...")
    feat = feat.sort_values(["user_id","score"], ascending=[True, False])
    top10 = feat.groupby("user_id").head(10)[["user_id","item_id"]]

    top10.to_csv(OUT_SUBMIT, index=False)
    print("[OK] saved:", OUT_SUBMIT)

    with open(LOG_META, "w", encoding="utf-8") as f:
        f.write(f"created_at_utc={datetime.utcnow().isoformat()}Z\n")
        f.write(f"TRAIN_PATH={TRAIN_PATH}\nSUB_PATH={SUB_PATH}\nMODEL_PATH={MODEL_PATH}\n")
        f.write(f"VALID_DAYS={VALID_DAYS}\nTRAIN_RECENT_DAYS={TRAIN_RECENT_DAYS}\n")
        f.write(f"CAND_PER_USER={CAND_PER_USER}\nEASE_CAND={EASE_CAND}\nPOP_POOL={POP_POOL}\n")
        f.write(f"TOP_ITEMS={TOP_ITEMS}\nLAMBDA={LAMBDA}\nDECAY_DAYS={DECAY_DAYS}\n")
        f.write(f"submit_rows={len(top10)} submit_users={top10['user_id'].nunique()}\n")
    print("[INFO] S19 submit completed")

if __name__ == "__main__":
    main()
