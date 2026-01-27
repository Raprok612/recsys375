import pandas as pd
import numpy as np

BASE = "/root/projects/recsys375"
TRAIN_PATH = f"{BASE}/data/train.parquet"
OUT_PATH = f"{BASE}/results/submission_rule_recent30.csv"

TOP_K = 10
FALLBACK_K = 200  # 부족한 유저 채울 때 사용할 글로벌 인기 후보

# 가중치: 구매/카트/조회 (필요하면 나중에 조정)
W = {"purchase": 6.0, "cart": 3.0, "view": 1.0}

# 시간 감쇠(일 단위). 값이 작을수록 "최근"에 더 민감
TAU_DAYS = 7.0


def main():
    # 필요한 컬럼만 로드 (전체 유저 목록 확보 위해 user_id는 반드시 포함)
    df = pd.read_parquet(TRAIN_PATH, columns=["user_id", "item_id", "event_type", "event_time"])
    df["event_time"] = pd.to_datetime(df["event_time"], utc=True)

    # 전체 유저 목록(대회는 모든 유저에 대해 10개씩 필요)
    all_users = df["user_id"].drop_duplicates()

    # 최근 30일만 사용 (규칙 기반 스코어는 최근만으로 계산)
    max_t = df["event_time"].max()
    cutoff = max_t - pd.Timedelta(days=30)
    df_recent = df[df["event_time"] >= cutoff].copy()

    # 이벤트 가중치 + 시간 감쇠 가중치
    df_recent["w_event"] = df_recent["event_type"].map(W).fillna(0.0)
    age_days = (max_t - df_recent["event_time"]).dt.total_seconds() / (3600 * 24)
    df_recent["w_time"] = np.exp(-age_days / TAU_DAYS)
    df_recent["score"] = df_recent["w_event"] * df_recent["w_time"]

    # 유저-아이템 점수 합산
    ui = df_recent.groupby(["user_id", "item_id"], as_index=False)["score"].sum()

    # 글로벌 fallback: 최근 30일 view 인기
    pop = (
        df_recent[df_recent["event_type"] == "view"]["item_id"]
        .value_counts()
        .head(FALLBACK_K)
        .index
        .tolist()
    )

    # 유저별 Top-K 생성 + 부족하면 fallback으로 채우기
    new_rows = []
    for uid, g in ui.groupby("user_id", sort=False):
        top_items = g.sort_values("score", ascending=False)["item_id"].tolist()

        seen = set()
        picked = []
        for it in top_items:
            if it not in seen:
                picked.append(it)
                seen.add(it)
            if len(picked) == TOP_K:
                break

        if len(picked) < TOP_K:
            for it in pop:
                if it not in seen:
                    picked.append(it)
                    seen.add(it)
                if len(picked) == TOP_K:
                    break

        for it in picked[:TOP_K]:
            new_rows.append((uid, it))

    out = pd.DataFrame(new_rows, columns=["user_id", "item_id"])

    # ===== 누락 유저 채우기 =====
    existing_users = out["user_id"].drop_duplicates()
    missing_users = all_users[~all_users.isin(existing_users)]
    print(f"[INFO] all_users={len(all_users)} existing={len(existing_users)} missing={len(missing_users)}")

    if len(missing_users) > 0:
        fill_rows = []
        pop10 = pop[:TOP_K]
        for uid in missing_users.tolist():
            for it in pop10:
                fill_rows.append((uid, it))
        fill_df = pd.DataFrame(fill_rows, columns=["user_id", "item_id"])
        out = pd.concat([out, fill_df], ignore_index=True)
   
    # ===== user_id 내부 순서 보장 (제출용 핵심) =====
    out = out.groupby("user_id", group_keys=False).apply(
        lambda x: x.head(TOP_K)
    )
    # 저장
    out.to_csv(OUT_PATH, index=False)
    print(f"[OK] saved: {OUT_PATH} | rows={len(out)} | users={out['user_id'].nunique()}")


if __name__ == "__main__":
    main()
