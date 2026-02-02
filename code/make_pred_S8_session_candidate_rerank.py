import pandas as pd
from collections import defaultdict

TRAIN = "../data/train.parquet"
OUT = "../results/submit_20260131_S8_session_candidate_rerank.csv"

TOPN_POP = 50        # 전역 후보
TOPK = 10
WINDOW_DAYS = 7      # 세션 신호
MAX_SEED_ITEMS = 2   # 최근 본 아이템 1~2개

def main():
    df = pd.read_parquet(
        TRAIN,
        columns=["user_id","item_id","event_type","event_time","category_code"]
    )
    df["event_time"] = pd.to_datetime(df["event_time"], utc=True)

    # 1) 전역 popularity (view+cart+purchase)
    pop = (
        df.groupby("item_id")
          .size()
          .sort_values(ascending=False)
          .head(TOPN_POP)
          .index.tolist()
    )

    # item -> category
    item2cat = (
        df.dropna(subset=["category_code"])
          .drop_duplicates("item_id")
          .set_index("item_id")["category_code"]
          .to_dict()
    )

    # category -> items (pop 순서 유지)
    cat2items = defaultdict(list)
    for it in pop:
        c = item2cat.get(it)
        if c:
            cat2items[c].append(it)

    # 2) 최근 7일 view에서 유저별 최근 아이템 1~2개
    max_time = df["event_time"].max()
    recent_view = df[
        (df["event_type"] == "view") &
        (df["event_time"] >= max_time - pd.Timedelta(days=WINDOW_DAYS))
    ].sort_values(["user_id","event_time"])

    user_seeds = {}
    for u, g in recent_view.groupby("user_id", sort=False):
        # 최근 MAX_SEED_ITEMS개
        seeds = g["item_id"].dropna().tail(MAX_SEED_ITEMS).tolist()
        if seeds:
            user_seeds[u] = seeds

    users = df["user_id"].dropna().unique()
    rows = []

    for u in users:
        cand = []
        seeds = user_seeds.get(u, [])

        # 3) 세션 기반 후보군
        for it in seeds:
            c = item2cat.get(it)
            if c:
                for x in cat2items.get(c, []):
                    if x not in cand:
                        cand.append(x)
                    if len(cand) >= TOPN_POP:
                        break
            if len(cand) >= TOPN_POP:
                break

        # 4) 전역 pop으로 채움
        for it in pop:
            if it not in cand:
                cand.append(it)
            if len(cand) >= TOPN_POP:
                break

        # 5) 리랭크: seeds와 같은 카테고리 우선
        ranked = []
        seed_cats = {item2cat.get(it) for it in seeds if item2cat.get(it)}
        for it in cand:
            if item2cat.get(it) in seed_cats:
                ranked.append(it)
        for it in cand:
            if it not in ranked:
                ranked.append(it)

        for it in ranked[:TOPK]:
            rows.append((u, it))

    out = pd.DataFrame(rows, columns=["user_id","item_id"])
    out.to_csv(OUT, index=False)
    print("[OK] saved:", OUT)
    print("rows:", len(out), "users:", out["user_id"].nunique())

if __name__ == "__main__":
    main()
