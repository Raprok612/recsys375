import pandas as pd

TRAIN = "../data/train.parquet"
OUT = "../results/user_history_14d.parquet"

# 기준: train의 마지막 날짜 기준으로 과거 14일
HISTORY_DAYS = 14

def main():
    df = pd.read_parquet(
        TRAIN,
        columns=["user_id", "item_id", "event_type", "event_time"]
    )

    df["event_time"] = pd.to_datetime(df["event_time"], utc=True, errors="coerce")
    df = df.dropna(subset=["user_id", "item_id", "event_type", "event_time"])

    max_time = df["event_time"].max()
    start_time = max_time - pd.Timedelta(days=HISTORY_DAYS)

    hist = df[df["event_time"] >= start_time].copy()

    hist.to_parquet(OUT, index=False)

    print("[OK] user history saved")
    print(" period:", start_time, "~", max_time)
    print(" rows:", len(hist))
    print(" users:", hist["user_id"].nunique())

if __name__ == "__main__":
    main()
