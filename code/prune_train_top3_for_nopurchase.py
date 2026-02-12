import pandas as pd
import numpy as np

TRAIN = "../data/train.parquet"
OUT   = "../data/train_pruned_purall_cart_top3view.parquet"

# pruning에 쓰는 가중치(학습 가중치와 동일하게 갈 필요는 없고, "강한 신호 강조"용)
W = {"view": 1.0, "cart": 8.0, "purchase": 15.0}
DECAY_DAYS = 14  # 최근성 반영(대회 평가가 3월 초라 2월 말 신호를 더 살림)

def main():
    df = pd.read_parquet(
        TRAIN,
        columns=["user_id", "item_id", "event_type", "event_time"]
    )
    df["event_time"] = pd.to_datetime(df["event_time"], utc=True)

    max_time = df["event_time"].max()
    days_ago = (max_time - df["event_time"]).dt.total_seconds().astype("float32") / 86400.0
    df["date_w"] = np.exp(-days_ago / np.float32(DECAY_DAYS)).astype("float32")
    df["event_w"] = df["event_type"].map(W).fillna(1.0).astype("float32")
    df["score"] = (df["event_w"] * df["date_w"]).astype("float32")

    # 1) purchase 유저 식별
    pur_users = set(df.loc[df["event_type"] == "purchase", "user_id"].unique())

    # 2) purchase 유저: 전부 유지
    keep_pur = df["user_id"].isin(pur_users)

    # 3) purchase 없는 유저: cart는 전부 유지
    no_pur = ~keep_pur
    keep_cart = no_pur & (df["event_type"] == "cart")

    # 4) purchase 없는 유저: (user,item) 점수 합으로 top3 item만 유지 (주로 view가 걸리도록 설계)
    df_np = df.loc[no_pur, ["user_id", "item_id", "score"]].copy()
    ui = (
        df_np.groupby(["user_id", "item_id"], sort=False)["score"]
            .sum()
            .reset_index()
    )
    # user별 top3 item
    ui["rank"] = ui.groupby("user_id")["score"].rank(method="first", ascending=False)
    top3 = ui.loc[ui["rank"] <= 3, ["user_id", "item_id"]]

    # top3 (user,item)로 join해서 keep mask 생성
    # (대용량이라 merge로 처리)
    df_key = df.loc[no_pur, ["user_id", "item_id"]].copy()
    df_key["_row"] = np.arange(len(df_key), dtype=np.int64)

    hit = df_key.merge(top3, on=["user_id","item_id"], how="inner")["_row"].to_numpy()
    keep_top3 = np.zeros(len(df_key), dtype=bool)
    keep_top3[hit] = True

    # no_pur 구간에 대해 최종 keep: cart 전부 + top3 item 관련 이벤트
    keep_np = np.zeros(len(df), dtype=bool)
    keep_np[no_pur.to_numpy().nonzero()[0]] = (keep_cart[no_pur].to_numpy() | keep_top3)

    keep = keep_pur.to_numpy() | keep_np

    out = df.loc[keep, ["user_id","item_id","event_type","event_time"]].copy()

    # 저장
    out.to_parquet(OUT, index=False)

    # 리포트
    print("[OK] saved:", OUT)
    print(f"orig_rows: {len(df):,}")
    print(f"kept_rows: {len(out):,}  (ratio={len(out)/len(df):.3f})")
    print(f"users_total: {df['user_id'].nunique():,}")
    print(f"purchase_users: {len(pur_users):,}")
    # purchase 없는 유저 중 top3 커버 확인(샘플)
    np_users = df.loc[no_pur, "user_id"].nunique()
    print(f"no_purchase_users: {np_users:,}")

if __name__ == "__main__":
    main()
