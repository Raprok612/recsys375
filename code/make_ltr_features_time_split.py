import os
from pathlib import Path
import numpy as np
import pandas as pd

# ============================================================
# LTR Step2: Feature generation for (user,item) candidates
# Input:
#   - ../data/ltr/candidates_time_split.parquet : (user_id, item_id, label)
#   - ../data/train.parquet : events
# Output:
#   - ../data/ltr/features_time_split.parquet : candidates + features
#
# Features (TRAIN-only, time-safe):
#   - ui_fw_sum: sum(event_weight * time_decay) for (user,item)
#   - ui_cnt_view/cart/purchase: counts per (user,item)
#   - ui_last_days_ago: recency of last interaction for (user,item)
#   - u_cnt_view/cart/purchase: user activity counts
#   - u_fw_sum: user total weighted strength
#   - i_cnt_view/cart/purchase: item popularity counts
#   - i_fw_sum: item total weighted strength
#   - i_user_nunique: number of unique users who interacted with item
# ============================================================

TRAIN_PATH = "../data/train.parquet"
CAND_PATH  = "../data/ltr/candidates_time_split.parquet"
OUT_DIR    = "../data/ltr"
OUT_FEAT   = os.path.join(OUT_DIR, "features_time_split.parquet")

# Must match Step1 settings to remain consistent & time-safe
VALID_DAYS = 7
TRAIN_RECENT_DAYS = 120

W = {"view": 1.0, "cart": 4.0, "purchase": 12.0}
DECAY_DAYS = 14

def ensure_dir(p: str) -> None:
    Path(p).mkdir(parents=True, exist_ok=True)

def main():
    ensure_dir(OUT_DIR)

    cand = pd.read_parquet(CAND_PATH)
    need_cols = {"user_id","item_id","label"}
    if not need_cols.issubset(set(cand.columns)):
        raise ValueError(f"candidates file must contain {need_cols}, got {cand.columns.tolist()}")

    df = pd.read_parquet(TRAIN_PATH, columns=["user_id","item_id","event_type","event_time"])
    df["event_time"] = pd.to_datetime(df["event_time"], utc=True)

    # time split (same as Step1)
    max_time = df["event_time"].max()
    valid_start = max_time - pd.Timedelta(days=VALID_DAYS)

    df_train = df[df["event_time"] < valid_start].copy()

    # optional recent window on TRAIN split (same as Step1)
    if TRAIN_RECENT_DAYS is not None and TRAIN_RECENT_DAYS > 0:
        train_cut = valid_start - pd.Timedelta(days=TRAIN_RECENT_DAYS)
        df_train = df_train[df_train["event_time"] >= train_cut].copy()

    df_train = df_train[df_train["event_type"].isin(W)].copy()

    # weights (TRAIN-only)
    max_time_train = df_train["event_time"].max()
    df_train["ew"] = df_train["event_type"].map(W).astype("float32")
    days_ago = (max_time_train - df_train["event_time"]).dt.total_seconds().astype("float32") / 86400.0
    df_train["tw"] = np.exp(-days_ago / np.float32(DECAY_DAYS)).astype("float32")
    df_train["fw"] = (df_train["ew"] * df_train["tw"]).astype("float32")
    df_train["days_ago"] = days_ago

    print(f"[INFO] TRAIN for features rows={len(df_train):,} (recent_days={TRAIN_RECENT_DAYS})")
    print(f"[INFO] candidates rows={len(cand):,}")

    # ---------- (user,item) aggregates ----------
    ui_fw_sum = df_train.groupby(["user_id","item_id"], sort=False)["fw"].sum().rename("ui_fw_sum")
    ui_last_days = df_train.groupby(["user_id","item_id"], sort=False)["days_ago"].min().rename("ui_last_days_ago")

    # event-type counts per (user,item)
    ui_type_cnt = (
        df_train.pivot_table(index=["user_id","item_id"], columns="event_type", values="fw",
                             aggfunc="size", fill_value=0)
        .astype("int32")
    )
    # ensure columns exist
    for k in ["view","cart","purchase"]:
        if k not in ui_type_cnt.columns:
            ui_type_cnt[k] = 0
    ui_type_cnt = ui_type_cnt[["view","cart","purchase"]]
    ui_type_cnt.columns = ["ui_cnt_view","ui_cnt_cart","ui_cnt_purchase"]

    ui = pd.concat([ui_fw_sum, ui_last_days, ui_type_cnt], axis=1).reset_index()

    # ---------- user aggregates ----------
    u_fw_sum = df_train.groupby("user_id", sort=False)["fw"].sum().rename("u_fw_sum")
    u_type_cnt = (
        df_train.pivot_table(index="user_id", columns="event_type", values="fw",
                             aggfunc="size", fill_value=0)
        .astype("int32")
    )
    for k in ["view","cart","purchase"]:
        if k not in u_type_cnt.columns:
            u_type_cnt[k] = 0
    u_type_cnt = u_type_cnt[["view","cart","purchase"]]
    u_type_cnt.columns = ["u_cnt_view","u_cnt_cart","u_cnt_purchase"]

    u = pd.concat([u_fw_sum, u_type_cnt], axis=1).reset_index()

    # ---------- item aggregates ----------
    i_fw_sum = df_train.groupby("item_id", sort=False)["fw"].sum().rename("i_fw_sum")
    i_type_cnt = (
        df_train.pivot_table(index="item_id", columns="event_type", values="fw",
                             aggfunc="size", fill_value=0)
        .astype("int32")
    )
    for k in ["view","cart","purchase"]:
        if k not in i_type_cnt.columns:
            i_type_cnt[k] = 0
    i_type_cnt = i_type_cnt[["view","cart","purchase"]]
    i_type_cnt.columns = ["i_cnt_view","i_cnt_cart","i_cnt_purchase"]

    i_user_nunique = df_train.groupby("item_id", sort=False)["user_id"].nunique().astype("int32").rename("i_user_nunique")

    it = pd.concat([i_fw_sum, i_type_cnt, i_user_nunique], axis=1).reset_index()

    # ---------- join features onto candidates ----------
    feat = cand.merge(ui, on=["user_id","item_id"], how="left")
    feat = feat.merge(u, on="user_id", how="left")
    feat = feat.merge(it, on="item_id", how="left")

    # fill missing (never seen in TRAIN)
    fill0 = [
        "ui_fw_sum","u_fw_sum","i_fw_sum",
        "ui_cnt_view","ui_cnt_cart","ui_cnt_purchase",
        "u_cnt_view","u_cnt_cart","u_cnt_purchase",
        "i_cnt_view","i_cnt_cart","i_cnt_purchase",
        "i_user_nunique"
    ]
    for c in fill0:
        if c in feat.columns:
            feat[c] = feat[c].fillna(0)

    # recency: if missing, set large number
    if "ui_last_days_ago" in feat.columns:
        feat["ui_last_days_ago"] = feat["ui_last_days_ago"].fillna(9999.0).astype("float32")

    # dtype cleanup
    feat["label"] = feat["label"].astype("int8")

    feat.to_parquet(OUT_FEAT, index=False)
    print("[OK] saved:", OUT_FEAT)
    print("[INFO] feature rows:", len(feat), "cols:", feat.shape[1])
    print("[INFO] positives:", int(feat["label"].sum()))
    print("[INFO] Step2 completed")

if __name__ == "__main__":
    main()
