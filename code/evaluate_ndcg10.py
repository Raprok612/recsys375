# evaluate_ndcg10.py
import pandas as pd
import numpy as np
from datetime import timezone

# =========================
# Config (여기만 바꾸세요)
# =========================

TRAIN_PARQUET = "../data/train.parquet"
PRED_CSV = "../results/pred.csv"
VALID_GT_OUT = "../results/valid_gt.csv"

# 마지막 7일을 validation으로 사용 (train이 2019-11-01 ~ 2020-02-29 라고 했으니)
# 표본 적어서 2월말 ~ 3월초에서 2월초로 변경
VALID_START = "2020-02-01 00:00:00+00:00"
VALID_END   = "2020-02-08 00:00:00+00:00"

K = 10


def dcg_at_k(rels, k=10):
    rels = np.asarray(rels)[:k]
    if rels.size == 0:
        return 0.0
    discounts = 1.0 / np.log2(np.arange(2, rels.size + 2))
    return float((rels * discounts).sum())


def ndcg_at_k(pred_items, true_items_set, k=10):
    if not true_items_set:
        return None  # GT 없는 유저는 제외(정책 고정)
    rels = [1.0 if it in true_items_set else 0.0 for it in pred_items[:k]]
    dcg = dcg_at_k(rels, k)
    # IDCG: 정답 개수만큼 1이 앞에 온다고 가정
    ideal_len = min(len(true_items_set), k)
    idcg = dcg_at_k([1.0] * ideal_len, k)
    return (dcg / idcg) if idcg > 0 else 0.0


def main():
    # 1) train 로드
    df = pd.read_parquet(TRAIN_PARQUET)
    # event_time 파싱 (UTC 문자열 -> tz-aware)
    df["event_time"] = pd.to_datetime(df["event_time"], utc=True, errors="coerce")

    # 2) validation GT 생성: 마지막 7일 purchase
    valid_mask = (df["event_time"] >= pd.Timestamp(VALID_START)) & (df["event_time"] < pd.Timestamp(VALID_END))
    gt = df.loc[valid_mask & (df["event_type"] == "purchase"), ["user_id", "item_id"]].dropna()

    # 유저별 정답 item set
    gt_group = gt.groupby("user_id")["item_id"].apply(lambda s: set(s.tolist()))
    gt_users = set(gt_group.index)

    # 저장(검증 확인용)
    gt.reset_index(drop=True).to_csv(VALID_GT_OUT, index=False)
    print(f"[OK] valid_gt saved: {VALID_GT_OUT}")
    print(f"     gt_users={len(gt_users):,}  gt_rows={len(gt):,}")

    # 3) pred 로드 (제출 파일)
    pred = pd.read_csv(PRED_CSV)
    if not {"user_id", "item_id"}.issubset(pred.columns):
        raise ValueError("pred.csv must have columns: user_id, item_id")

    # 유저별 추천 리스트 (순서 유지)
    pred_group = pred.groupby("user_id")["item_id"].apply(list)

    # 4) NDCG@10 계산 (GT 있는 유저만)
    ndcgs = []
    missing_pred = 0

    for u in gt_users:
        if u not in pred_group.index:
            missing_pred += 1
            continue
        score = ndcg_at_k(pred_group.loc[u], gt_group.loc[u], k=K)
        if score is not None:
            ndcgs.append(score)

    if len(ndcgs) == 0:
        raise RuntimeError("No users to evaluate. Check VALID range or pred file.")

    print(f"[RESULT] NDCG@{K} = {np.mean(ndcgs):.6f}")
    print(f"         evaluated_users={len(ndcgs):,} / gt_users={len(gt_users):,}")
    print(f"         users_missing_pred={missing_pred:,}")

if __name__ == "__main__":
    main()
