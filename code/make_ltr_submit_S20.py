import os
import gc
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from xgboost import XGBRanker

# =======================
# Paths
# =======================
TRAIN_PATH = "../data/train.parquet"
SUB_PATH   = "../data/sample_submission.csv"
MODEL_PATH = "../models/xgb_ranker_time_split_v2.json"

OUT_DIR    = "../results"
OUT_SUBMIT = os.path.join(OUT_DIR, "submit_20260205_S20_LTR_xgbranker_hybrid.csv")
LOG_META   = os.path.join(OUT_DIR, "submit_20260205_S20_LTR_xgbranker_hybrid.meta.txt")

# =======================
# Time safety
# =======================
VALID_DAYS = 7
TRAIN_RECENT_DAYS = 120

# =======================
# Candidate config (OOM-safe)
# =======================
TOP_ITEMS = 3000
CAND_PER_USER = 200
EASE_CAND = 140
POP_POOL = 1500
USER_BATCH = 5000

# =======================
# Weights
# =======================
W = {"view": 1.0, "cart": 4.0, "purchase": 12.0}
DECAY_SHORT = 7
DECAY_LONG  = 28
ALPHA_SHORT = 0.4
ALPHA_LONG  = 0.6
LAMBDA = 800.0

# =======================
def ensure_dir(p):
    Path(p).mkdir(parents=True, exist_ok=True)

def exp_decay(days_ago, tau):
    return np.exp(-days_ago / np.float32(tau)).astype("float32")

def build_ease_B(X, lam):
    G = (X.T @ X).astype(np.float32)
    diag = np.arange(G.shape[0])
    G[diag, diag] += np.float32(lam)
    P = np.linalg.inv(G.toarray()).astype(np.float32)
    d = np.diag(P).astype(np.float32)
    B = (-P / d[None, :]).astype(np.float32)
    B[diag, diag] = 0.0
    del G, P
    gc.collect()
    return B

def main():
    ensure_dir(OUT_DIR)

    # ---------- load ----------
    df = pd.read_parquet(TRAIN_PATH, columns=["user_id","item_id","event_type","event_time"])
    df["event_time"] = pd.to_datetime(df["event_time"], utc=True)
    max_time = df["event_time"].max()
    train_end = max_time - pd.Timedelta(days=VALID_DAYS)

    df = df[df["event_time"] < train_end].copy()
    cut = train_end - pd.Timedelta(days=TRAIN_RECENT_DAYS)
    df = df[df["event_time"] >= cut].copy()
    df = df[df["event_type"].isin(W)].copy()

    # ---------- weights ----------
    anchor = df["event_time"].max()
    days_ago = (anchor - df["event_time"]).dt.total_seconds().astype("float32") / 86400.0
    df["ew"] = df["event_type"].map(W).astype("float32")
    df["fw_s"] = df["ew"] * exp_decay(days_ago, DECAY_SHORT)
    df["fw_l"] = df["ew"] * exp_decay(days_ago, DECAY_LONG)
    df["fw_h"] = (ALPHA_SHORT * df["fw_s"] + ALPHA_LONG * df["fw_l"]).astype("float32")
    df["days_ago"] = days_ago

    # ---------- POP ----------
    pop_items = (
        df.groupby("item_id")["fw_h"].sum()
        .sort_values(ascending=False)
        .head(POP_POOL).index.tolist()
    )

    # ---------- EASE-lite for candidates ----------
    top_items = (
        df.groupby("item_id")["fw_h"].sum()
        .sort_values(ascending=False)
        .head(TOP_ITEMS).index.tolist()
    )
    df2 = df[df["item_id"].isin(set(top_items))].copy()

    users = df2["user_id"].unique()
    items = np.array(top_items, dtype=object)
    u2i = {u:i for i,u in enumerate(users)}
    it2i = {it:i for i,it in enumerate(items)}
    inv_it = {i:it for it,i in it2i.items()}

    r = df2["user_id"].map(u2i).to_numpy()
    c = df2["item_id"].map(it2i).to_numpy()
    v = df2["fw_h"].to_numpy()
    X = csr_matrix((v, (r, c)), shape=(len(users), len(items)), dtype=np.float32)

    print(f"[INFO] EASE users={len(users):,} items={len(items):,} nnz={X.nnz:,}")
    B = build_ease_B(X, LAMBDA)
    print("[INFO] EASE ready.")

    # ---------- load model ----------
    model = XGBRanker()
    model.load_model(MODEL_PATH)

    sub_users = pd.read_csv(SUB_PATH, usecols=["user_id"])["user_id"].unique().tolist()
    results = []

    # ---------- batch inference ----------
    for s in range(0, len(sub_users), USER_BATCH):
        batch_users = sub_users[s:s+USER_BATCH]
        cand_rows = []

        for u in batch_users:
            cand = []
            if u in u2i:
                uid = u2i[u]
                scores = np.asarray(X[uid] @ B).ravel().astype(np.float32)
                k = min(EASE_CAND, scores.size)
                if k > 0:
                    idx = np.argpartition(-scores, k)[:k]
                    idx = idx[np.argsort(-scores[idx])]
                    cand = [inv_it[i] for i in idx.tolist()]
            seen = set(cand)
            for it in pop_items:
                if it not in seen:
                    cand.append(it)
                if len(cand) >= CAND_PER_USER:
                    break
            for it in cand[:CAND_PER_USER]:
                cand_rows.append((u, it))

        cand_df = pd.DataFrame(cand_rows, columns=["user_id","item_id"])

        # ---------- features (v2) ----------
        # reuse aggregates quickly
        feat = cand_df.merge(
            df.groupby(["user_id","item_id"], sort=False).agg(
                ui_fw_h=("fw_h","sum"),
                ui_fw_s=("fw_s","sum"),
                ui_fw_l=("fw_l","sum"),
                ui_last_days_ago=("days_ago","min"),
                ui_cnt_view=("event_type", lambda x: (x=="view").sum()),
                ui_cnt_cart=("event_type", lambda x: (x=="cart").sum()),
                ui_cnt_purchase=("event_type", lambda x: (x=="purchase").sum()),
            ).reset_index(),
            on=["user_id","item_id"], how="left"
        ).fillna(0)

        feat_cols = [
            "ui_fw_h","ui_fw_s","ui_fw_l","ui_last_days_ago",
            "ui_cnt_view","ui_cnt_cart","ui_cnt_purchase"
        ]
        Xf = feat[feat_cols].to_numpy(dtype=np.float32)
        scores = model.predict(Xf)
        feat["score"] = scores

        top10 = feat.sort_values(["user_id","score"], ascending=[True, False]) \
                    .groupby("user_id").head(10)[["user_id","item_id"]]
        results.append(top10)

        del cand_df, feat
        gc.collect()

    out = pd.concat(results, ignore_index=True)
    out.to_csv(OUT_SUBMIT, index=False)
    print("[OK] saved:", OUT_SUBMIT)

    with open(LOG_META, "w") as f:
        f.write(f"created_at_utc={datetime.utcnow().isoformat()}Z\n")
        f.write(f"submit_rows={len(out)} submit_users={out.user_id.nunique()}\n")

    print("[INFO] S20 submit completed")

if __name__ == "__main__":
    main()
