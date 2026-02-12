import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from collections import defaultdict
import gc

# =========================
# S14: S9 + PRUNED TRAIN
# =========================
TRAIN = "../data/train_pruned_purall_cart_top5view.parquet"
SUB   = "../data/sample_submission.csv"
OUT   = "../results/submit_20260203_S14_ease_lite_history_decay_pruned_top5.csv"

# ===== 튜닝 포인트 (S9과 완전히 동일) =====
USE_RECENT_DAYS = 90
DECAY_DAYS = 14
TOP_ITEMS = 5000
LAMBDA = 800.0
HIST_BOOST = 2.5
EASE_SCALE = 1.8
TOPK = 10
POP_FALLBACK = 300

W = {"view": 1.0, "cart": 4.0, "purchase": 12.0}

def main():
    df = pd.read_parquet(
        TRAIN,
        columns=["user_id","item_id","event_type","event_time"]
    )
    df["event_time"] = pd.to_datetime(df["event_time"], utc=True)

    # 최근 window
    max_time = df["event_time"].max()
    cutoff = max_time - pd.Timedelta(days=USE_RECENT_DAYS)
    df = df[df["event_time"] >= cutoff].copy()

    df = df[df["event_type"].isin(W)].copy()
    df["w"] = df["event_type"].map(W).astype("float32")

    # time decay
    days_ago = (max_time - df["event_time"]).dt.total_seconds().astype("float32") / 86400.0
    df["tw"] = np.exp(-days_ago / np.float32(DECAY_DAYS)).astype("float32")
    df["fw"] = (df["w"] * df["tw"]).astype("float32")

    # global pop (fallback)
    pop = (
        df.groupby("item_id")["fw"].sum()
          .sort_values(ascending=False)
          .head(POP_FALLBACK)
          .index.tolist()
    )

    # EASE 대상 아이템 제한
    top_items = (
        df.groupby("item_id")["fw"].sum()
          .sort_values(ascending=False)
          .head(TOP_ITEMS)
          .index.tolist()
    )
    top_set = set(top_items)
    df2 = df[df["item_id"].isin(top_set)].copy()

    # user/item maps
    users = df2["user_id"].unique()
    items = np.array(top_items, dtype=object)
    u2i = {u:i for i,u in enumerate(users)}
    it2i = {it:i for i,it in enumerate(items)}
    inv_it = {i:it for it,i in it2i.items()}

    r = df2["user_id"].map(u2i).to_numpy()
    c = df2["item_id"].map(it2i).to_numpy()
    v = df2["fw"].to_numpy()

    X = csr_matrix((v, (r, c)), shape=(len(users), len(items)), dtype=np.float32)

    print(f"[INFO] S14 | users={len(users):,} items={len(items):,} nnz={X.nnz:,}")

    # ===== EASE fit =====
    G = (X.T @ X).toarray().astype(np.float32)
    diag = np.arange(G.shape[0])
    G[diag, diag] += np.float32(LAMBDA)

    P = np.linalg.inv(G).astype(np.float32)
    del G
    gc.collect()

    d = np.diag(P).astype(np.float32)
    B = (-P / d[None, :]).astype(np.float32)
    B[diag, diag] = 0.0
    del P
    gc.collect()

    # submission users
    sub_users = pd.read_csv(SUB, usecols=["user_id"])["user_id"].unique()
    known = set(u2i.keys())

    # history
    hist = defaultdict(set)
    for u, it in zip(df2["user_id"].to_numpy(), df2["item_id"].to_numpy()):
        hist[u].add(it)

    rows = []
    for u in sub_users:
        recs = []

        if u in known:
            uid = u2i[u]
            user_vec = X[uid]
            scores = np.asarray(user_vec @ B).ravel().astype(np.float32) * np.float32(EASE_SCALE)

            seen_cols = user_vec.indices
            seen_vals = user_vec.data
            if len(seen_cols) > 0:
                scores[seen_cols] += (seen_vals * np.float32(HIST_BOOST))

            if scores.size > TOPK:
                cand = np.argpartition(-scores, TOPK)[:TOPK]
                cand = cand[np.argsort(-scores[cand])]
            else:
                cand = np.argsort(-scores)[:TOPK]

            for ix in cand.tolist():
                recs.append(inv_it[ix])

        seen = set(recs)
        for it in pop:
            if it not in seen:
                recs.append(it)
                seen.add(it)
            if len(recs) >= TOPK:
                break

        if len(recs) < TOPK:
            for it in top_items:
                if it not in seen:
                    recs.append(it)
                if len(recs) >= TOPK:
                    break

        for it in recs[:TOPK]:
            rows.append((u, it))

    out = pd.DataFrame(rows, columns=["user_id","item_id"])
    out.to_csv(OUT, index=False)

    print("[OK] saved:", OUT)
    print(f"[INFO] S14 completed")

if __name__ == "__main__":
    main()
