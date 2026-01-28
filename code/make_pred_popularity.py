# make_pred_popularity.py
import pandas as pd

TRAIN_PARQUET = "../data/train.parquet"
OUT_PRED = "../results/pred.csv"
TOPK = 10

def main():
    df = pd.read_parquet(TRAIN_PARQUET)

    # 구매 기준 인기 아이템
    popular_items = (
        df[df["event_type"] == "purchase"]
        .groupby("item_id")
        .size()
        .sort_values(ascending=False)
        .head(TOPK)
        .index
        .tolist()
    )

    # 모든 유저
    users = df["user_id"].unique()

    rows = []
    for u in users:
        for it in popular_items:
            rows.append((u, it))

    pred = pd.DataFrame(rows, columns=["user_id", "item_id"])
    pred.to_csv(OUT_PRED, index=False)
    print(f"[OK] pred.csv saved: {OUT_PRED}")
    print(f"     users={len(users):,} rows={len(pred):,}")

if __name__ == "__main__":
    main()
