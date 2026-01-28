import pandas as pd

# 입력
HIST_PRED = "../results/pred_history_simple.csv"  # UUID 기준
TRAIN = "../data/train.parquet"
OUT = "../results/pred_history_plus_pop.csv"

TOPK = 10

def main():
    # 1) 히스토리 기반 추천
    hist = pd.read_csv(HIST_PRED)
    hist_users = set(hist["user_id"].unique())

    # 2) 전체 유저 목록
    all_users = pd.read_parquet(TRAIN, columns=["user_id"])["user_id"].unique()
    all_users = set(all_users)

    missing_users = list(all_users - hist_users)
    print("missing_users:", len(missing_users))

    # 3) popularity_recent30 계산
    df = pd.read_parquet(TRAIN, columns=["item_id","event_type","event_time"])
    df["event_time"] = pd.to_datetime(df["event_time"], utc=True)
    cutoff = df["event_time"].max() - pd.Timedelta(days=30)
    pop_items = (
        df[(df["event_time"] >= cutoff) & (df["event_type"]=="purchase")]
        .groupby("item_id").size()
        .sort_values(ascending=False)
        .head(TOPK)
        .index.tolist()
    )

    # 4) missing user 채우기
    rows = []
    for u in missing_users:
        for it in pop_items:
            rows.append((u, it))

    fill = pd.DataFrame(rows, columns=["user_id","item_id"])

    # 5) 병합
    final = pd.concat([hist, fill], ignore_index=True)

    # 6) 안전 체크
    vc = final.groupby("user_id").size()
    assert vc.min() == TOPK and vc.max() == TOPK
    assert final["user_id"].nunique() == len(all_users)

    final.to_csv(OUT, index=False)
    print("[OK] saved:", OUT)
    print("rows:", len(final), "users:", final["user_id"].nunique())

if __name__ == "__main__":
    main()
