import pandas as pd
import pickle

PRED_IN = "../results/pred_history_plus_pop.csv"
SUB_OUT = "../results/submit_20260128_S2_history_plus_pop.csv"

USER_MAP = "../data/user2idx.pkl"
ITEM_MAP = "../data/item2idx.pkl"

def main():
    pred = pd.read_csv(PRED_IN)

    user2idx = pickle.load(open(USER_MAP, "rb"))
    item2idx = pickle.load(open(ITEM_MAP, "rb"))

    pred["user_id"] = pred["user_id"].map(user2idx)
    pred["item_id"] = pred["item_id"].map(item2idx)

    # 매핑 실패가 있으면 제출 불가
    bu = int(pred["user_id"].isna().sum())
    bi = int(pred["item_id"].isna().sum())
    if bu or bi:
        raise ValueError(f"mapping failed: bad_users={bu}, bad_items={bi}")

    pred = pred.astype({"user_id": "int64", "item_id": "int64"})
    pred.to_csv(SUB_OUT, index=False)

    print(f"[OK] saved: {SUB_OUT}")
    print(pred.head(3))
    print(pred.dtypes)

if __name__ == "__main__":
    main()
