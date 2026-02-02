import pandas as pd
from collections import defaultdict, Counter

TRAIN = "../data/train.parquet"
OUT = "../results/item_cooccur_purchase_top50.parquet"

TOP_M_ITEMS = 5000          # 빈도 상위 M개 아이템만 co-occur 계산 (메모리/시간 안정)
MAX_ITEMS_PER_USER = 30     # 유저당 최근 구매 아이템 최대 L개만 사용 (n^2 폭발 방지)
TOPK_NEI = 50               # 아이템별 이웃 TOPK

def main():
    df = pd.read_parquet(
        TRAIN,
        columns=["user_id", "item_id", "event_type", "event_time"]
    )
    df["event_time"] = pd.to_datetime(df["event_time"], utc=True)

    buy = df[df["event_type"] == "purchase"].copy()
    if buy.empty:
        raise RuntimeError("No purchase events found.")

    # 1) 상위 M 아이템만 유지
    top_items = (
        buy["item_id"].value_counts()
        .head(TOP_M_ITEMS)
        .index
    )
    buy = buy[buy["item_id"].isin(top_items)]

    print(f"[INFO] purchase rows (filtered to top{TOP_M_ITEMS} items): {len(buy):,}")
    print(f"[INFO] users (filtered): {buy['user_id'].nunique():,}")
    print(f"[INFO] items (filtered): {buy['item_id'].nunique():,}")

    # 2) 유저별 최근 구매 아이템 L개 추출
    buy = buy.sort_values(["user_id", "event_time"])
    # 각 유저별로 최근 MAX_ITEMS_PER_USER개
    buy = buy.groupby("user_id", sort=False).tail(MAX_ITEMS_PER_USER)

    print(f"[INFO] after tail({MAX_ITEMS_PER_USER}) rows: {len(buy):,}")

    # 3) co-occurrence 카운트 (아이템 i와 함께 등장한 j)
    co = defaultdict(Counter)

    # groupby(user) -> set(items) (중복 제거)
    for u, g in buy.groupby("user_id", sort=False):
        items = g["item_id"].dropna().unique().tolist()
        if len(items) < 2:
            continue
        # 작은 리스트 n^2 (<= 30)
        for i in items:
            ci = co[i]
            for j in items:
                if j != i:
                    ci[j] += 1

    # 4) 아이템별 TOPK 이웃으로 압축 저장
    rows = []
    for i, cnt in co.items():
        for j, c in cnt.most_common(TOPK_NEI):
            rows.append((i, j, int(c)))

    out = pd.DataFrame(rows, columns=["item_id", "neighbor_item_id", "count"])
    out.to_parquet(OUT, index=False)

    print("[OK] saved:", OUT)
    print("pairs:", len(out))
    print(out.head(5))

if __name__ == "__main__":
    main()
