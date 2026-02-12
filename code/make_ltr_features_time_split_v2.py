import os
from pathlib import Path
import numpy as np
import pandas as pd

# ============================================================
# Feature Step2-v2 (Hybrid decay features)
# - adds: fw_short7, fw_long28 for (user,item), user, item
# - keeps: existing v1 features
# Output:
#   ../data/ltr/features_time_split_v2.parquet
# ============================================================

TRAIN_PATH = "../data/train.parquet"
CAND_PATH  = "../data/ltr/candidates_time_split.parquet"
OUT_DIR    = "../data/ltr"
OUT_FEAT   = os.path.join(OUT_DIR, "features_time_split_v2.parquet")

VALID_DAYS = 7
TRAIN_RECENT_DAYS = 120

W = {"view": 1.0, "cart": 4.0, "purchase": 12.0}

# Hybrid decay settings (team-lead idea)
DECAY_SHORT = 7
DECAY_LONG  = 28
ALPHA_SHORT = 0.4
ALPHA_LONG  = 0.6

def ensure_dir(p: str) -> None:
    Path(p).mkdir(parents=True, exist_ok=True)

def exp_decay(days_ago: np.ndarray, tau: float) -> np.ndarray:
    return np.exp(-days_ago / np.float32(tau)).astype("float32")

def main():
    ensure_dir(OUT_DIR)

    cand = pd.read_parquet(CAND_PATH)
    df = pd.read_parquet(TRAIN_PATH, columns=["user_id","item_id","event_type","event_time"])
    df["event_time"] = pd.to_datetime(df["event_time"], utc=True)

    max_time = df["event_time"].max()
    valid_start = max_time - pd.Timedelta(days=VALID_DAYS)

    df_train = df[df["event_time"] < valid_start].copy()

    if TRAIN_RECENT_DAYS and TRAIN_RECENT_DAYS > 0:
        train_cut = valid_start - pd.Timedelta(days=TRAIN_RECENT_DAYS)
        df_train = df_train[df_train["event_time"] >= train_cut].copy()

    df_train = df_train[df_train["event_type"].isin(W)].copy()

    # days_ago anchored at end of TRAIN split
    anchor = df_train["event_time"].max()
    days_ago = (anchor - df_train["event_time"]).dt.total_seconds().astype("float32") / 86400.0
    df_train["days_ago"] = days_ago

    df_train["ew"] = df_train["event_type"].map(W).astype("float32")

    # short / long decays
    df_train["tw_s"] = exp_decay(df_train["days_ago"].to_numpy(), DECAY_SHORT)
    df_train["tw_l"] = exp_decay(df_train["days_ago"].to_numpy(), DECAY_LONG)

    df_train["fw_s"] = (df_train["ew"] * df_train["tw_s"]).astype("float32")
    df_train["fw_l"] = (df_train["ew"] * df_train["tw_l"]).astype("float32")
    df_train["fw_h"] = (ALPHA_SHORT * df_train["fw_s"] + ALPHA_LONG * df_train["fw_l"]).astype("float32")

    print(f"[INFO] TRAIN rows={len(df_train):,} recent_days={TRAIN_RECENT_DAYS}")
    print(f"[INFO] candidates rows={len(cand):,}")

    # ---------- (user,item) ----------
    ui_fw_h = df_train.groupby(["user_id","item_id"], sort=False)["fw_h"].sum().rename("ui_fw_h")
    ui_fw_s = df_train.groupby(["user_id","item_id"], sort=False)["fw_s"].sum().rename("ui_fw_s")
    ui_fw_l = df_train.groupby(["user_id","item_id"], sort=False)["fw_l"].sum().rename("ui_fw_l")
    ui_last_days = df_train.groupby(["user_id","item_id"], sort=False)["days_ago"].min().rename("ui_last_days_ago")

    ui_type_cnt = (
        df_train.pivot_table(index=["user_id","item_id"], columns="event_type",
                             values="ew", aggfunc="size", fill_value=0)
        .astype("int32")
    )
    for k in ["view","cart","purchase"]:
        if k not in ui_type_cnt.columns:
            ui_type_cnt[k] = 0
    ui_type_cnt = ui_type_cnt[["view","cart","purchase"]]
    ui_type_cnt.columns = ["ui_cnt_view","ui_cnt_cart","ui_cnt_purchase"]

    ui = pd.concat([ui_fw_h, ui_fw_s, ui_fw_l, ui_last_days, ui_type_cnt], axis=1).reset_index()

    # ---------- user ----------
    u_fw_h = df_train.groupby("user_id", sort=False)["fw_h"].sum().rename("u_fw_h")
    u_fw_s = df_train.groupby("user_id", sort=False)["fw_s"].sum().rename("u_fw_s")
    u_fw_l = df_train.groupby("user_id", sort=False)["fw_l"].sum().rename("u_fw_l")

    u_type_cnt = (
        df_train.pivot_table(index="user_id", columns="event_type",
                             values="ew", aggfunc="size", fill_value=0)
        .astype("int32")
    )
    for k in ["view","cart","purchase"]:
        if k not in u_type_cnt.columns:
            u_type_cnt[k] = 0
    u_type_cnt = u_type_cnt[["view","cart","purchase"]]
    u_type_cnt.columns = ["u_cnt_view","u_cnt_cart","u_cnt_purchase"]

    u = pd.concat([u_fw_h, u_fw_s, u_fw_l, u_type_cnt], axis=1).reset_index()
    u["u_fw_h_log"] = np.log1p(u["u_fw_h"]).astype("float32")

    # ---------- item ----------
    i_fw_h = df_train.groupby("item_id", sort=False)["fw_h"].sum().rename("i_fw_h")
    i_fw_s = df_train.groupby("item_id", sort=False)["fw_s"].sum().rename("i_fw_s")
    i_fw_l = df_train.groupby("item_id", sort=False)["fw_l"].sum().rename("i_fw_l")

    i_type_cnt = (
        df_train.pivot_table(index="item_id", columns="event_type",
                             values="ew", aggfunc="size", fill_value=0)
        .astype("int32")
    )
    for k in ["view","cart","purchase"]:
        if k not in i_type_cnt.columns:
            i_type_cnt[k] = 0
    i_type_cnt = i_type_cnt[["view","cart","purchase"]]
    i_type_cnt.columns = ["i_cnt_view","i_cnt_cart","i_cnt_purchase"]

    i_user_nunique = df_train.groupby("item_id", sort=False)["user_id"].nunique().astype("int32").rename("i_user_nunique")

    it = pd.concat([i_fw_h, i_fw_s, i_fw_l, i_type_cnt, i_user_nunique], axis=1).reset_index()

    # ---------- join ----------
    feat = cand.merge(ui, on=["user_id","item_id"], how="left")
    feat = feat.merge(u, on="user_id", how="left")
    feat = feat.merge(it, on="item_id", how="left")

    fill0 = [
        "ui_fw_h","ui_fw_s","ui_fw_l",
        "u_fw_h","u_fw_s","u_fw_l",
        "i_fw_h","i_fw_s","i_fw_l",
        "ui_cnt_view","ui_cnt_cart","ui_cnt_purchase",
        "u_cnt_view","u_cnt_cart","u_cnt_purchase",
        "i_cnt_view","i_cnt_cart","i_cnt_purchase",
        "i_user_nunique","u_fw_h_log"
    ]
    for c in fill0:
        if c in feat.columns:
            feat[c] = feat[c].fillna(0)

    feat["ui_last_days_ago"] = feat["ui_last_days_ago"].fillna(9999.0).astype("float32")
    feat["label"] = feat["label"].astype("int8")

    feat.to_parquet(OUT_FEAT, index=False)
    print("[OK] saved:", OUT_FEAT)
    print("[INFO] rows:", len(feat), "cols:", feat.shape[1])
    print("[INFO] positives:", int(feat["label"].sum()))
    print("[INFO] Step2-v2 completed")

if __name__ == "__main__":
    main()
