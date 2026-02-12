import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
import gc

# =========================
# S18: S15 + history boost split by event_type
# =========================
TRAIN = "../data/train.parquet"
SUB   = "../data/sample_submission.csv"
OUT   = "../results/submit_20260205_S18_ease_recent60_decay14_histSplit.csv"

USE_RECENT_DAYS = 60
DECAY_DAYS = 14
TOP_ITEMS = 5000
LAMBDA = 800.0
EASE_SCALE = 1.8
TOPK = 10
POP_FALLBACK = 300

# event weight (same as S15)
W = {"view": 1.0, "cart": 4.0, "purchase": 12.0}

# ✅ history boost split
HIST_BOOST = {
    "view": 1.0,
    "cart": 2.5,
    "purchase": 3.5,
}

def main():
    print("[INFO] TRAIN =", TRAIN)
    print("[INFO] OUT   =", OUT)

    df = pd.read_parquet(TRAIN, columns=["user_id","item_id","event_type","event_time"])
    df["event_time"] = pd.to_datetime(df["event_time"], utc=True)

    max_time = df["event_time"].max()
    cutoff = max_time - pd.Timedelta(days=USE_RECENT_DAYS)
    df = df[df["event_time"] >= cutoff].copy()

    df = df[df["event_type"].isin(W)].copy()
    df["w"] = df["event_type"].map(W).astype("float32")

    days_ago = (max_time - df["event_time"]).dt.total_seconds().astype("float32") / 86400.0
    df["tw"] = np.exp(-days_ago / np.float32(DECAY_DAYS)).astype("float32")
    df["fw"] = (df["w"] * df["tw"]).astype("float32")

    pop = (
        df.groupby("item_id")["fw"].sum()
          .sort_values(ascending=False)
          .head(POP_FALLBACK)
          .index.tolist()
    )

    top_items = (
        df.groupby("item_id")["fw"].sum()
          .sort_values(ascending=False)
          .head(TOP_ITEMS)
          .index.tolist()
    )
    top_set = set(top_items)
    df2 = df[df["item_id"].isin(top_set)].copy()

    users = df2["user_id"].unique()
    items = np.array(top_items, dtype=object)
    u2i = {u:i for i,u in enumerate(users)}
    it2i = {it:i for i,it in enumerate(items)}
    inv_it = {i:it for it,i in it2i.items()}

    r = df2["user_id"].map(u2i).to_numpy()
    c = df2["item_id"].map(it2i).to_numpy()
    v = df2["fw"].to_numpy()

    X = csr_matrix((v, (r, c)), shape=(len(users), len(items)), dtype=np.float32)

    print(f"[INFO] S18 | users={len(users):,} items={len(items):,} nnz={X.nnz:,}")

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

    # history map: (user,item) -> max event_type boost
    ui_evt = (
        df2.groupby(["user_id","item_id"])["event_type"]
           .agg(lambda x: x.iloc[-1])
           .reset_index()
    )
    hist_map = {}
    for u,it,ev in ui_evt.itertuples(index=False):
        hist_map.setdefault(u, {})[it] = HIST_BOOST.get(ev, 1.0)

    sub_users = pd.read_csv(SUB, usecols=["user_id"])["user_id"].unique()
    known = set(u2i.keys())

    rows = []
    for u in sub_users:
        recs = []

        if u in known:
            uid = u2i[u]
            user_vec = X[uid]
            scores = np.asarray(user_vec @ B).ravel().astype(np.float32) * np.float32(EASE_SCALE)

            if u in hist_map:
                for it,boost in hist_map[u].items():
                    ix = it2i.get(it)
                    if ix is not None:
                        scores[ix] += boost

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

        for it in recs[:TOPK]:
            rows.append((u, it))

    out = pd.DataFrame(rows, columns=["user_id","item_id"])
    out.to_csv(OUT, index=False)

    print("[OK] saved:", OUT)
    print("[INFO] S18 completed")

if __name__ == "__main__":
    main()
