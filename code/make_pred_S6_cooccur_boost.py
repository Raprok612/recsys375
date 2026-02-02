import pandas as pd
from collections import defaultdict

TRAIN = "../data/train.parquet"
COOCCUR = "../results/item_cooccur_purchase_top50.parquet"
OUT = "../results/submit_20260129_S6_cooccur_boost.csv"
TOPK = 10
BOOST_K = 5  # co-occur 아이템을 앞에 배치할 개수

def main():
    # 1) popularity
    df = pd.read_parquet(
        TRAIN,
        columns=["user_id", "item_id", "event_type", "event_time"]
    )
    df["event_time"] = pd.to_datetime(df["event_time"], utc=True)

    buy = df[df["event_type"] == "purchase"].copy()

    pop = (
        buy.groupby("item_id")
           .size()
           .sort_values(ascending=False)
           .index.tolist()
    )

    # 2) user last purchase
    buy_sorted = buy.sort_values(["user_id", "event_time"])
    last_buy = buy_sorted.drop_duplicates("user_id", keep="last")
    user_last_item = dict(zip(last_buy["user_id"], last_buy["item_id"]))

    # 3) load co-occur neighbors
    co = pd.read_parquet(COOCCUR)
    nei_map = defaultdict(list)
    for i, j, c in co.itertuples(index=False):
        nei_map[i].append(j)

    # 4) build submission
    users = df["user_id"].dropna().unique()
    rows = []

    for u in users:
        recs = []

        # co-occur boost
        last_it = user_last_item.get(u)
        if last_it in nei_map:
            for it in nei_map[last_it][:BOOST_K]:
                if it not in recs:
                    recs.append(it)

        # popularity fallback
        for it in pop:
            if it not in recs:
                recs.append(it)
            if len(recs) == TOPK:
                break

        for it in recs[:TOPK]:
            rows.append((u, it))

    out = pd.DataFrame(rows, columns=["user_id", "item_id"])
    out.to_csv(OUT, index=False)

    print("[OK] saved:", OUT)
    print("rows:", len(out), "users:", out["user_id"].nunique())

if __name__ == "__main__":
    main()
