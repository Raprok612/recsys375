import pandas as pd

df = pd.read_parquet("../data/train.parquet", columns=["user_id","item_id"])

user2idx = {u:i for i,u in enumerate(df["user_id"].unique())}
item2idx = {i:j for j,i in enumerate(df["item_id"].unique())}

pd.to_pickle(user2idx, "../data/user2idx.pkl")
pd.to_pickle(item2idx, "../data/item2idx.pkl")

print("user map:", len(user2idx))
print("item map:", len(item2idx))