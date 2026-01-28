import pandas as pd
import numpy as np

TRAIN_PARQUET = "../data/train.parquet"
PRED_CSV = "../results/pred.csv"
K = 10

def dcg_at_k(rels, k=10):
    rels = np.asarray(rels)[:k]
    if rels.size == 0:
        return 0.0
    discounts = 1.0 / np.log2(np.arange(2, rels.size + 2))
    return float((rels * discounts).sum())

def ndcg_at_k(pred_items, true_items_set, k=10):
    if not true_items_set:
        return None
    rels = [1.0 if it in true_items_set else 0.0 for it in pred_items[:k]]
    dcg = dcg_at_k(rels, k)
    ideal_len = min(len(true_items_set), k)
    idcg = dcg_at_k([1.0] * ideal_len, k)
    return (dcg / idcg) if idcg > 0 else 0.0

def main():
    # 1) load train
    df = pd.read_parquet(TRAIN_PARQUET, columns=["user_id","item_id","event_time","event_type"])
    df["event_time"] = pd.to_datetime(df["event_time"], utc=True, errors="coerce")
    df = df.dropna(subset=["user_id","item_id","event_time","event_type"])

    # 2) user별 "마지막 purchase 1개"를 GT로 만들기
    pur = df[df["event_type"] == "purchase"].copy()
    pur = pur.sort_values(["user_id","event_time"])
    last_pur = pur.groupby("user_id").tail(1)  # user별 마지막 구매 1개

    # GT: user_id -> {item_id}
    gt_group = last_pur.groupby("user_id")["item_id"].apply(lambda s: set(s.tolist()))
    gt_users = set(gt_group.index)

    print(f"[OK] LOO GT prepared: gt_users={len(gt_users):,}, gt_rows={len(last_pur):,}")

    # 3) load pred
    pred = pd.read_csv(PRED_CSV)
    pred_group = pred.groupby("user_id")["item_id"].apply(list)

    # 4) ndcg
    ndcgs = []
    missing_pred = 0
    for u in gt_users:
        if u not in pred_group.index:
            missing_pred += 1
            continue
        s = ndcg_at_k(pred_group.loc[u], gt_group.loc[u], k=K)
        if s is not None:
            ndcgs.append(s)

    print(f"[RESULT] LOO NDCG@{K} = {np.mean(ndcgs):.6f}")
    print(f"         evaluated_users={len(ndcgs):,} / gt_users={len(gt_users):,}")
    print(f"         users_missing_pred={missing_pred:,}")

if __name__ == "__main__":
    main()
