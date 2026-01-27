import pandas as pd
from collections import Counter

BASE = "/root/projects/recsys375"

ALS_SUB = f"{BASE}/results/submission_als.csv"
TRAIN_PATH = f"{BASE}/data/train.parquet"
OUT_PATH = f"{BASE}/results/submission_als_pop.csv"

TOP_K = 10
FALLBACK_K = 50  # 인기 아이템 후보 수

def main():
    # 1) ALS 결과 로드
    sub = pd.read_csv(ALS_SUB)

    # 2) 인기 아이템 계산 (view 기준)
    train = pd.read_parquet(
        TRAIN_PATH,
        columns=["item_id", "event_type"]
    )
    popular_items = (
        train[train["event_type"] == "view"]["item_id"]
        .value_counts()
        .head(FALLBACK_K)
        .index
        .tolist()
    )

    

    # 2) 인기 아이템 계산 (최근 30일 view 기준)
    train = pd.read_parquet(
        TRAIN_PATH,
        columns=["item_id", "event_type", "event_time"]
    )
    train["event_time"] = pd.to_datetime(train["event_time"], utc=True)

    cutoff = train["event_time"].max() - pd.Timedelta(days=30)
    popular_items = (
        train[(train["event_type"] == "view") & (train["event_time"] >= cutoff)]["item_id"]
        .value_counts()
        .head(FALLBACK_K)
        .index
        .tolist()
    )

    # 3) 유저별 추천 보정
    new_rows = []
    for uid, g in sub.groupby("user_id"):
        items = g["item_id"].tolist()

        # 부족하면 인기 아이템으로 채움
        if len(items) < TOP_K:
            for it in popular_items:
                if it not in items:
                    items.append(it)
                if len(items) == TOP_K:
                    break

        items = items[:TOP_K]
        for it in items:
            new_rows.append((uid, it))

    OUT_PATH = f"{BASE}/results/submission_als_pop_recent30.csv"

    new_sub = pd.DataFrame(new_rows, columns=["user_id", "item_id"])
    new_sub.to_csv(OUT_PATH, index=False)

    print(f"[OK] saved: {OUT_PATH}")


if __name__ == "__main__":
    main()
