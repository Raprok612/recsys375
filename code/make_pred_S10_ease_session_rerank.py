
import pandas as pd
from collections import defaultdict

# ===== 경로 =====
TRAIN = "../data/train.parquet"
BASE_PRED = "../results/submit_20260202_S9_ease_lite_history_decay.csv"
OUT = "../results/submit_20260203_S10_ease_session_rerank.csv"

# ===== 설정 =====
SESSION_DAYS = 7        # 최근 N일 세션
RERANK_TOPK = 3         # Top3만 재정렬

def main():
    # 1) base prediction 로드
    base = pd.read_csv(BASE_PRED)
    assert len(base) == 6382570

    # 2) 최근 세션 아이템 추출
    df = pd.read_parquet(
        TRAIN,
        columns=["user_id","item_id","user_session","event_time"]
    )
    df["event_time"] = pd.to_datetime(df["event_time"], utc=True)

    cutoff = df["event_time"].max() - pd.Timedelta(days=SESSION_DAYS)
    df = df[df["event_time"] >= cutoff]

    # 마지막 세션 기준 item list
    last_session = (
        df.sort_values("event_time")
          .groupby("user_id")
          .tail(1)[["user_id","user_session"]]
    )

    df = df.merge(last_session, on=["user_id","user_session"], how="inner")

    session_items = (
        df.groupby("user_id")["item_id"]
          .apply(list)
          .to_dict()
    )

    # 3) rerank
    out_rows = []
    for uid, g in base.groupby("user_id", sort=False):
        items = g["item_id"].tolist()

        if uid in session_items:
            sess = set(session_items[uid])
            head = []
            tail = []

            for it in items:
                if it in sess and len(head) < RERANK_TOPK:
                    head.append(it)
                else:
                    tail.append(it)

            new_items = head + tail
            new_items = new_items[:10]
        else:
            new_items = items

        for it in new_items:
            out_rows.append((uid, it))

    out = pd.DataFrame(out_rows, columns=["user_id","item_id"])
    out.to_csv(OUT, index=False)

    print("[OK] saved:", OUT)
    print("rows:", len(out), "users:", out["user_id"].nunique())

if __name__ == "__main__":
    main()
