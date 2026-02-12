import os
import gc
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, diags
from xgboost import XGBRanker

# =======================
# Paths
# =======================
TRAIN_PATH = "../data/train.parquet"
SUB_PATH   = "../data/sample_submission.csv"
MODEL_PATH = "../models/xgb_ranker_time_split_v2.json"

OUT_DIR    = "../results"
OUT_SUBMIT = os.path.join(OUT_DIR, "submit_20260205_S21_LTR_xgbranker_hybrid_fullfeat.csv")
LOG_META   = os.path.join(OUT_DIR, "submit_20260205_S21_LTR_xgbranker_hybrid_fullfeat.meta.txt")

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
# Weights (Hybrid decay)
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
    # X: csr (users x items)
    # Build Gram on sparse, then dense inverse (items x items). items=3000 -> OK.
    G = (X.T @ X).astype(np.float32)  # sparse

    n = G.shape[0]
    # Add lambda * I in sparse-safe way
    G = G + diags([np.float32(lam)] * n, offsets=0, format="csr", dtype=np.float32)

    P = np.linalg.inv(G.toarray()).astype(np.float32)
    d = np.diag(P).astype(np.float32)
    B = (-P / d[None, :]).astype(np.float32)
    B[np.arange(n), np.arange(n)] = 0.0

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
    df["days_ago"] = days_ago
    df["ew"] = df["event_type"].map(W).astype("float32")

    tw_s = exp_decay(days_ago.to_numpy(), DECAY_SHORT)
    tw_l = exp_decay(days_ago.to_numpy(), DECAY_LONG)

    df["fw_s"] = (df["ew"].to_numpy() * tw_s).astype("float32")
    df["fw_l"] = (df["ew"].to_numpy() * tw_l).astype("float32")
    df["fw_h"] = (ALPHA_SHORT * df["fw_s"].to_numpy() + ALPHA_LONG * df["fw_l"].to_numpy()).astype("float32")

    # ---------- POP ----------
    pop_items = (
        df.groupby("item_id")["fw_h"].sum()
        .sort_values(ascending=False)
        .head(POP_POOL).index.tolist()
    )

    # ---------- global user/item aggregates (v2 features) ----------
    # user
    u_fw = df.groupby("user_id", sort=False).agg(
        u_fw_h=("fw_h","sum"),
        u_fw_s=("fw_s","sum"),
        u_fw_l=("fw_l","sum"),
        u_cnt_view=("event_type", lambda x: (x=="view").sum()),
        u_cnt_cart=("event_type", lambda x: (x=="cart").sum()),
        u_cnt_purchase=("event_type", lambda x: (x=="purchase").sum()),
    ).reset_index()
    u_fw["u_fw_h_log"] = np.log1p(u_fw["u_fw_h"]).astype("float32")

    # item
    it_fw = df.groupby("item_id", sort=False).agg(
        i_fw_h=("fw_h","sum"),
        i_fw_s=("fw_s","sum"),
        i_fw_l=("fw_l","sum"),
        i_cnt_view=("event_type", lambda x: (x=="view").sum()),
        i_cnt_cart=("event_type", lambda x: (x=="cart").sum()),
        i_cnt_purchase=("event_type", lambda x: (x=="purchase").sum()),
        i_user_nunique=("user_id","nunique"),
    ).reset_index()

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

    # ---------- load model v2 (expects 21 features) ----------
    model = XGBRanker()
    model.load_model(MODEL_PATH)

    # ---------- submission users ----------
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
                    seen.add(it)
                if len(cand) >= CAND_PER_USER:
                    break

            for it in cand[:CAND_PER_USER]:
                cand_rows.append((u, it))

        cand_df = pd.DataFrame(cand_rows, columns=["user_id","item_id"])

        # ---------- (user,item) aggregates for v2 (batch join) ----------
        ui = df.groupby(["user_id","item_id"], sort=False).agg(
            ui_fw_h=("fw_h","sum"),
            ui_fw_s=("fw_s","sum"),
            ui_fw_l=("fw_l","sum"),
            ui_last_days_ago=("days_ago","min"),
            ui_cnt_view=("event_type", lambda x: (x=="view").sum()),
            ui_cnt_cart=("event_type", lambda x: (x=="cart").sum()),
            ui_cnt_purchase=("event_type", lambda x: (x=="purchase").sum()),
        ).reset_index()

        feat = cand_df.merge(ui, on=["user_id","item_id"], how="left")
        feat = feat.merge(u_fw, on="user_id", how="left")
        feat = feat.merge(it_fw, on="item_id", how="left")

        # fill NA
        for col in [
            "ui_fw_h","ui_fw_s","ui_fw_l","ui_last_days_ago",
            "ui_cnt_view","ui_cnt_cart","ui_cnt_purchase",
            "u_fw_h","u_fw_s","u_fw_l","u_cnt_view","u_cnt_cart","u_cnt_purchase","u_fw_h_log",
            "i_fw_h","i_fw_s","i_fw_l","i_cnt_view","i_cnt_cart","i_cnt_purchase","i_user_nunique"
        ]:
            if col == "ui_last_days_ago":
                feat[col] = feat[col].fillna(9999.0)
            else:
                feat[col] = feat[col].fillna(0)

        feat_cols = [
            "ui_fw_h","ui_fw_s","ui_fw_l","ui_last_days_ago",
            "ui_cnt_view","ui_cnt_cart","ui_cnt_purchase",
            "u_fw_h","u_fw_s","u_fw_l","u_cnt_view","u_cnt_cart","u_cnt_purchase","u_fw_h_log",
            "i_fw_h","i_fw_s","i_fw_l","i_cnt_view","i_cnt_cart","i_cnt_purchase","i_user_nunique"
        ]

        Xf = feat[feat_cols].to_numpy(dtype=np.float32)
        scores = model.predict(Xf).astype(np.float32)
        feat["score"] = scores

        top10 = (
            feat.sort_values(["user_id","score"], ascending=[True, False])
                .groupby("user_id").head(10)[["user_id","item_id"]]
        )
        results.append(top10)

        # cleanup
        del cand_df, ui, feat, Xf, scores
        gc.collect()

        print(f"[INFO] batch done: {s}~{min(s+USER_BATCH, len(sub_users))} users")

    out = pd.concat(results, ignore_index=True)
    out.to_csv(OUT_SUBMIT, index=False)
    print("[OK] saved:", OUT_SUBMIT)

    with open(LOG_META, "w") as f:
        f.write(f"created_at_utc={datetime.utcnow().isoformat()}Z\n")
        f.write(f"submit_rows={len(out)} submit_users={out.user_id.nunique()}\n")
        f.write(f"TOP_ITEMS={TOP_ITEMS} CAND_PER_USER={CAND_PER_USER} USER_BATCH={USER_BATCH}\n")

    print("[INFO] S21 submit completed")

if __name__ == "__main__":
    main()
