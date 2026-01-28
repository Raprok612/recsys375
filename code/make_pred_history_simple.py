import pandas as pd
from collections import defaultdict
import numpy as np

HIST = "../results/user_history_14d.parquet"
TRAIN = "../data/train.parquet"
OUT = "../results/pred_history_simple.csv"
TOPK = 10

EVENT_W = {
    "purchase": 10,
    "cart": 3,
    "view": 1,
}

def main():
    hist = pd.read_parquet(HIST)
    hist["w"] = hist["event_type"].map(EVENT_W).fillna(0)

    # 1) 최근 30일 popularity (fallback용)
    df = pd.read_parquet(TRAIN, columns=["item_id", "event_type", "event_time"])
    df["event_time"] = pd.to_datetime(df["event_time"], utc=True)
    cutoff = df["event_time"].max() - pd.Timedelta(days=30)
    pop = (
        df[(df["event_time"] >= cutoff) & (df["event_type"] == "purchase")]
        .groupby("item_id")
        .size()
        .sort_values(ascending=False)
        .index
        .tolist()
    )

    # 2) user별 history 기반 점수
    user_items = defaultdict(lambda: defaultdict(float))
    user_seen = defaultdict(set)

    for u, it, w in hist[["user_id", "item_id", "w"]].itertuples(index=False):
        user_items[u][it] += w
        user_seen[u].add(it)

    rows = []
    for u, score_dict in user_items.items():
        # 이미 본 아이템 제외
        cand = [(it, sc) for it, sc in score_dict.items() if it not in user_seen[u]]
        cand.sort(key=lambda x: -x[1])
        recs = [it for it, _ in cand[:TOPK]]

        # 부족하면 popularity로 채움
        if len(recs) < TOPK:
            for it in pop:
                if it not in user_seen[u] and it not in recs:
                    recs.append(it)
                if len(recs) == TOPK:
                    break

        for it in recs:
            rows.append((u, it))

    pred = pd.DataFrame(rows, columns=["user_id", "item_id"])
    pred.to_csv(OUT, index=False)
    print("[OK] saved:", OUT)
    print("rows:", len(pred), "users:", pred["user_id"].nunique())

if __name__ == "__main__":
    main()
