import pandas as pd

TRAIN = "../data/train.parquet"
OUT = "../results/submit_20260129_S4_pop7_catshoes.csv"
TOPK = 10
DAYS = 7

# EDA 상위 카테고리(최근 30일 기준) — S4는 이걸 확인용으로 활용
ALLOW_CATS = [
    "apparel.shoes",
    "apparel.shoes.slipons",
    # 필요하면 아래도 추가 가능:
    # "apparel.shoes.keds",
]

def main():
    df = pd.read_parquet(
        TRAIN,
        columns=["user_id", "item_id", "event_type", "event_time", "category_code"],
    )
    df["event_time"] = pd.to_datetime(df["event_time"], utc=True)

    users = df["user_id"].dropna().unique()
    max_time = df["event_time"].max()
    max_time_buy = df.loc[df["event_type"] == "purchase", "event_time"].max()
    cutoff = max_time_buy - pd.Timedelta(days=DAYS)

    # 1) 최근 7일 + 구매 + 카테고리 필터 popularity
    b7 = df[(df["event_type"] == "purchase") & (df["event_time"] >= cutoff)]
    b7_cat = b7[b7["category_code"].isin(ALLOW_CATS)]

    pop_cat = (
        b7_cat.groupby("item_id").size().sort_values(ascending=False).index.tolist()
    )
    pop_all7 = (
        b7.groupby("item_id").size().sort_values(ascending=False).index.tolist()
    )
    pop_all = (
        df[df["event_type"] == "purchase"]
        .groupby("item_id").size().sort_values(ascending=False).index.tolist()
    )

    # 2) TOP10 구성 (필터로 부족하면 최근7일 전체→전체기간으로 채움)
    top_items = []
    for src in (pop_cat, pop_all7, pop_all):
        for it in src:
            if it not in top_items:
                top_items.append(it)
            if len(top_items) == TOPK:
                break
        if len(top_items) == TOPK:
            break

    if len(top_items) < TOPK:
        raise RuntimeError(f"Not enough items to build TOP{TOPK}. got={len(top_items)}")

    # 3) 제출 파일 생성 (UUID 그대로)
    out_rows = [(u, it) for u in users for it in top_items]
    sub = pd.DataFrame(out_rows, columns=["user_id", "item_id"])
    sub.to_csv(OUT, index=False)

    print("[OK] saved:", OUT)
    print("period_purchase:", cutoff, "~", max_time_buy)
    print("users:", len(users), "rows:", len(sub))
    print("allow_cats:", ALLOW_CATS)
    print("top_items_source_counts:",
          {"cat_pool": len(pop_cat), "all7_pool": len(pop_all7), "all_pool": len(pop_all)})
    print("top_items_preview:", top_items[:10])

if __name__ == "__main__":
    main()
