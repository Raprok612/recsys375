import pandas as pd
from collections import defaultdict, Counter

TRAIN = "../data/train.parquet"
OUT = "../results/submit_20260129_S7_recent_view_category_rerank.csv"

TOPN_BASE = 50     # 후보군
TOPK = 10
WINDOW_DAYS = 30   # 최근성 (신호 많을 쪽)

def main():
    df = pd.read_parquet(
        TRAIN,
        columns=["user_id", "item_id", "event_type", "event_time", "category_code"]
    )
    df["event_time"] = pd.to_datetime(df["event_time"], utc=True)

    # ---------- 1) global popularity (view + cart + purchase)
    pop = (
        df.groupby("item_id")
          .size()
          .sort_values(ascending=False)
          .head(TOPN_BASE)
          .index.tolist()
    )

    # item -> category
    item2cat = (
        df.dropna(subset=["category_code"])
          .drop_duplicates("item_id")
          .set_index("item_id")["category_code"]
          .to_dict()
    )

    # ---------- 2) recent view-based user category
    max_time = df["event_time"].max()
    recent = df[
        (df["event_type"] == "view") &
        (df["event_time"] >= max_time - pd.Timedelta(days=WINDOW_DAYS))
    ]

    user_cat = {}
    for u, g in recent.groupby("user_id", sort=False):
        cnt = Counter(g["category_code"].dropna())
        if cnt:
            user_cat[u] = cnt.most_common(1)[0][0]

    # ---------- 3) build submission
    users = df["user_id"].dropna().unique()
    rows = []

    for u in users:
        recs = []
        pref_cat = user_cat.get(u)

        # 1) preferred category first
        if pref_cat:
            for it in pop:
                if item2cat.get(it) == pref_cat:
                    recs.append(it)
                if len(recs) >= TOPK:
                    break

        # 2) fill with rest
        for it in pop:
            if it not in recs:
                recs.append(it)
            if len(recs) >= TOPK:
                break

        for it in recs[:TOPK]:
            rows.append((u, it))

    out = pd.DataFrame(rows, columns=["user_id", "item_id"])
    out.to_csv(OUT, index=False)

    print("[OK] saved:", OUT)
    print("rows:", len(out), "users:", out["user_id"].nunique())

if __name__ == "__main__":
    main()
