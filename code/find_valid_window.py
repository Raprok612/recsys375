# find_valid_window.py
import pandas as pd

TRAIN_PARQUET = "../data/train.parquet"
WINDOW_DAYS = 7
TOPN = 15

def main():
    df = pd.read_parquet(TRAIN_PARQUET, columns=["event_time","event_type","user_id"])
    df["event_time"] = pd.to_datetime(df["event_time"], utc=True, errors="coerce")
    df = df[df["event_type"] == "purchase"].dropna(subset=["event_time","user_id"])

    # day 단위로 유니크 구매 유저 수
    df["day"] = df["event_time"].dt.floor("D")
    daily = df.groupby("day")["user_id"].nunique().sort_index()

    # 7일 이동합(유니크는 아니지만 "풍부한 구간" 찾기엔 충분)
    roll = daily.rolling(WINDOW_DAYS).sum()

    top = roll.sort_values(ascending=False).head(TOPN)
    print(f"=== Top {TOPN} windows by (sum of daily unique purchase users) over {WINDOW_DAYS} days ===")
    for day_end, val in top.items():
        start = (day_end - pd.Timedelta(days=WINDOW_DAYS-1)).strftime("%Y-%m-%d 00:00:00+00:00")
        end = (day_end + pd.Timedelta(days=1)).strftime("%Y-%m-%d 00:00:00+00:00")
        print(f"{start}  ~  {end}   approx_gt_users_sum={int(val)}")

if __name__ == "__main__":
    main()
