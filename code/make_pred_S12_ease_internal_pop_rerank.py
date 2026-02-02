import pandas as pd

TRAIN = "../data/train.parquet"
BASE  = "../results/submit_20260202_S9_ease_lite_history_decay.csv"
OUT   = "../results/submit_20260202_S12_ease_internal_pop_rerank.csv"

POP_DAYS = 30

def main():
    # base prediction
    base = pd.read_csv(BASE)

    # recent popularity
    df = pd.read_parquet(
        TRAIN,
        columns=["item_id","event_type","event_time"]
    )
    df["event_time"] = pd.to_datetime(df["event_time"], utc=True)

    cutoff = df["event_time"].max() - pd.Timedelta(days=POP_DAYS)
    df = df[df["event_time"] >= cutoff]

    # purchase 중심 popularity
    pop = (
        df[df["event_type"] == "purchase"]
        .groupby("item_id")
        .size()
        .to_dict()
    )

    out = []
    for uid, g in base.groupby("user_id", sort=False):
        items = g["item_id"].tolist()

        # Top10 내부 재정렬
        items = sorted(
            items,
            key=lambda x: pop.get(x, 0),
            reverse=True
        )

        for it in items[:10]:
            out.append((uid,it))

    out = pd.DataFrame(out, columns=["user_id","item_id"])
    out.to_csv(OUT, index=False)

    print("[OK] saved:", OUT)
    print("rows:", len(out), "users:", out["user_id"].nunique())

if __name__ == "__main__":
    main()
