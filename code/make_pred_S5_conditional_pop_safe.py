import pandas as pd

TRAIN = "../data/train.parquet"
OUT = "../results/submit_20260129_S5_conditional_pop_safe.csv"
TOPK = 10

def build_popularity(df):
    if len(df) == 0:
        return []
    return (
        df.groupby("item_id")
          .size()
          .sort_values(ascending=False)
          .index.tolist()
    )

def topk_fill(primary, fallback1, fallback2, k=10):
    # 중복 제거하며 k개 채움
    out = []
    for src in (primary, fallback1, fallback2):
        for it in src:
            if it not in out:
                out.append(it)
            if len(out) == k:
                return out
    # 여기 오면 데이터 자체가 이상한 케이스
    return out

def main():
    df = pd.read_parquet(
        TRAIN,
        columns=["user_id", "item_id", "event_type", "event_time"]
    )
    df["event_time"] = pd.to_datetime(df["event_time"], utc=True)

    users = df["user_id"].dropna().unique()

    buy = df[df["event_type"] == "purchase"].copy()
    max_time = buy["event_time"].max()

    cut7  = max_time - pd.Timedelta(days=7)
    cut30 = max_time - pd.Timedelta(days=30)

    pop7   = build_popularity(buy[buy["event_time"] >= cut7])
    pop30  = build_popularity(buy[buy["event_time"] >= cut30])
    popall = build_popularity(buy)

    # 각 pool이 TOPK를 못 채울 수 있으니, 미리 안전하게 TOPK 후보 리스트로 확정
    top7   = topk_fill(pop7,  pop30,  popall, k=TOPK)
    top30  = topk_fill(pop30, popall, pop7,   k=TOPK)
    topall = topk_fill(popall, pop30, pop7,   k=TOPK)

    users_7  = set(buy[buy["event_time"] >= cut7]["user_id"].unique())
    users_30 = set(buy[buy["event_time"] >= cut30]["user_id"].unique())

    rows = []
    for u in users:
        if u in users_7:
            recs = top7
        elif u in users_30:
            recs = top30
        else:
            recs = topall

        for it in recs:
            rows.append((u, it))

    sub = pd.DataFrame(rows, columns=["user_id", "item_id"])
    sub.to_csv(OUT, index=False)

    print("[OK] saved:", OUT)
    print("rows:", len(sub), "users:", sub["user_id"].nunique())
    print("groups:",
          "A(7d)=", len(users_7),
          "B(30d_only)=", len(users_30) - len(users_7),
          "C(cold)=", len(users) - len(users_30))
    print("top7:", top7)
    print("top30:", top30)
    print("topall:", topall)

if __name__ == "__main__":
    main()
