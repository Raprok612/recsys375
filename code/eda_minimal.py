import pandas as pd

TRAIN = "../data/train.parquet"

def main():
    df = pd.read_parquet(
        TRAIN,
        columns=["user_id", "item_id", "event_type", "event_time", "category_code"]
    )
    df["event_time"] = pd.to_datetime(df["event_time"], utc=True)

    # 구매 데이터만
    buy = df[df["event_type"] == "purchase"].copy()
    max_time = buy["event_time"].max()

    print("\n=== 1) 구매 유저 수 (window 비교) ===")
    for d in [7, 14, 30]:
        cutoff = max_time - pd.Timedelta(days=d)
        users = buy[buy["event_time"] >= cutoff]["user_id"].nunique()
        print(f"last {d:>2} days users: {users}")

    print("\n=== 2) active user 비율 (최근 14일) ===")
    cutoff14 = max_time - pd.Timedelta(days=14)
    b14 = buy[buy["event_time"] >= cutoff14]
    cnt = b14.groupby("user_id")["item_id"].nunique()
    total = cnt.shape[0]
    for k in [1, 2, 3]:
        print(f"purchase >= {k}: { (cnt >= k).sum() } / {total}")

    print("\n=== 3) 아이템 상위 집중도 (최근 30일) ===")
    cutoff30 = max_time - pd.Timedelta(days=30)
    b30 = buy[buy["event_time"] >= cutoff30]
    item_cnt = b30.groupby("item_id").size().sort_values(ascending=False)
    total_buy = item_cnt.sum()
    for k in [10, 50]:
        share = item_cnt.head(k).sum() / total_buy
        print(f"TOP{k} share: {share:.4f}")

    print("\n=== 4) 카테고리 분포 상위 (최근 30일) ===")
    cat_cnt = (
        b30.groupby("category_code")
        .size()
        .sort_values(ascending=False)
        .head(10)
    )
    print(cat_cnt)

    print("\n=== 5) 유저당 구매 아이템 수 분포 (최근 30일) ===")
    user_item_cnt = b30.groupby("user_id")["item_id"].nunique()
    print(user_item_cnt.describe(percentiles=[0.5, 0.75, 0.9, 0.95, 0.99]))

if __name__ == "__main__":
    main()
