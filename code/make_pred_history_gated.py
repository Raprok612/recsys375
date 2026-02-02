import pandas as pd
from collections import defaultdict

HIST = "../results/user_history_14d.parquet"
TRAIN = "../data/train.parquet"
OUT = "../results/pred_history_gated_pop.csv"
TOPK = 10

EVENT_W = {"purchase": 10, "cart": 3, "view": 1}
PURCHASE_MIN = 2  # gating 기준

def main():
    # 0) popularity_all (S1과 동일한 기준점)
    df_pop = pd.read_parquet(TRAIN, columns=["item_id", "event_type"])
    pop_items = (
        df_pop[df_pop["event_type"] == "purchase"]
        .groupby("item_id")
        .size()
        .sort_values(ascending=False)
        .head(TOPK)
        .index
        .tolist()
    )

    # 1) 최근 14일 히스토리
    hist = pd.read_parquet(HIST)
    hist["w"] = hist["event_type"].map(EVENT_W).fillna(0)

    # 2) user별 최근 14일 purchase 횟수로 active user 선별
    pur_cnt = (
        hist[hist["event_type"] == "purchase"]
        .groupby("user_id")["item_id"]
        .size()
    )
    active_users = set(pur_cnt[pur_cnt >= PURCHASE_MIN].index)

    # 3) active user에 대해서만 history 점수 집계
    user_scores = defaultdict(lambda: defaultdict(float))
    user_seen = defaultdict(set)

    # seen은 전체(중복/자기 자신 추천 방지용)
    for u, it in hist[["user_id", "item_id"]].itertuples(index=False):
        user_seen[u].add(it)

    # score는 active만
    hist_active = hist[hist["user_id"].isin(active_users)]
    for u, it, w in hist_active[["user_id", "item_id", "w"]].itertuples(index=False):
        user_scores[u][it] += float(w)

    # 4) 전체 유저에 대해 10개 생성: active는 history 기반, 나머지는 pop
    all_users = pd.read_parquet(TRAIN, columns=["user_id"])["user_id"].unique().tolist()

    rows = []
    for u in all_users:
        recs = []

        if u in active_users:
            # history 기반 후보(점수 높은 순) - 이미 본 것 제외
            cand = [(it, sc) for it, sc in user_scores[u].items() if it not in user_seen[u]]
            cand.sort(key=lambda x: -x[1])
            recs = [it for it, _ in cand[:TOPK]]

        # 부족/비활성 유저는 pop으로 채움
        if len(recs) < TOPK:
            for it in pop_items:
                if it not in user_seen[u] and it not in recs:
                    recs.append(it)
                if len(recs) == TOPK:
                    break

        # (극단 케이스 대비) 그래도 부족하면 seen 무시하고 pop으로 채움
        if len(recs) < TOPK:
            for it in pop_items:
                if it not in recs:
                    recs.append(it)
                if len(recs) == TOPK:
                    break

        for it in recs:
            rows.append((u, it))

    pred = pd.DataFrame(rows, columns=["user_id", "item_id"])
    pred.to_csv(OUT, index=False)

    print("[OK] saved:", OUT)
    print("rows:", len(pred), "users:", pred["user_id"].nunique())
    print("active_users:", len(active_users), "purchase_min:", PURCHASE_MIN)

if __name__ == "__main__":
    main()
