import pandas as pd

TRAIN = "../data/train.parquet"
OUT = "../results/submit_20260129_S7_2_recent_item_rerank.csv"

TOPN_BASE = 50
TOPK = 10
WINDOW_DAYS = 30

def main():
    df = pd.read_parquet(
        TRAIN,
        columns=["user_id", "item_id", "event_type", "event_time", "category_code"]
    )
    df["event_time"] = pd.to_datetime(df["event_time"], utc=True)

    # 1) global popularity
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

    # 2) user recent viewed item
    max_time = df["event_time"].max()
    recent_view = df[
        (df["event_type"] == "view") &
        (df["event_time"] >= max_time - pd.Timedelta(days=WINDOW_DAYS))
    ].sort_values(["user_id", "event_time"])

    user_last_item = (
        recent_view.drop_duplicates("user_id", keep="last")
        .set_index("user_id")["item_id"]
        .to_dict()
    )

    users = df["user_id"].unique()
    rows = []

    for u in users:
        recs = []
        last_item = user_last_item.get(u)
        pref_cat = item2cat.get(last_item)

        # 같은 카테고리 아이템 먼저
        if pref_cat:
            for it in pop:
                if item2cat.get(it) == pref_cat:
                    recs.append(it)
                if len(recs) >= TOPK:
                    break

        # 나머지 pop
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
