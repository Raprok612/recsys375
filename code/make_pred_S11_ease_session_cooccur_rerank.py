import pandas as pd
from collections import defaultdict

TRAIN = "../data/train.parquet"
BASE  = "../results/submit_20260202_S9_ease_lite_history_decay.csv"
OUT   = "../results/submit_20260203_S11_ease_session_cooccur_rerank.csv"

SESSION_DAYS = 7
TOPK_RERANK = 3

def main():
    base = pd.read_csv(BASE)

    df = pd.read_parquet(
        TRAIN,
        columns=["user_id","item_id","user_session","event_time"]
    )
    df["event_time"] = pd.to_datetime(df["event_time"], utc=True)

    cutoff = df["event_time"].max() - pd.Timedelta(days=SESSION_DAYS)
    df = df[df["event_time"] >= cutoff]

    # session 기준 co-occur
    co = defaultdict(lambda: defaultdict(int))
    for _, g in df.groupby(["user_id","user_session"]):
        items = g["item_id"].unique()
        for i in items:
            for j in items:
                if i != j:
                    co[i][j] += 1

    # 최근 세션 아이템
    last_sess = (
        df.sort_values("event_time")
          .groupby("user_id")
          .tail(1)
          .groupby("user_id")["item_id"]
          .apply(list)
          .to_dict()
    )

    out = []
    for uid, g in base.groupby("user_id", sort=False):
        items = g["item_id"].tolist()
        head = []

        if uid in last_sess:
            for it in last_sess[uid]:
                if it in co:
                    cand = sorted(co[it].items(), key=lambda x: -x[1])
                    for c,_ in cand:
                        if c in items and c not in head:
                            head.append(c)
                        if len(head) >= TOPK_RERANK:
                            break

        final = head + [i for i in items if i not in head]
        final = final[:10]

        for it in final:
            out.append((uid,it))

    out = pd.DataFrame(out, columns=["user_id","item_id"])
    out.to_csv(OUT, index=False)

    print("[OK] saved:", OUT)
    print("rows:", len(out), "users:", out["user_id"].nunique())

if __name__ == "__main__":
    main()
