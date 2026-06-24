
import pandas as pd

def build_graph_features(df: pd.DataFrame):
    data = df.copy()

    # account-level behavior
    acc_freq = data.groupby("account_id")["amount"].transform("count")
    acc_mean = data.groupby("account_id")["amount"].transform("mean")

    # merchant-level behavior
    merch_freq = data.groupby("merchant_id")["amount"].transform("count")

    # interaction repetition (proxy for graph edges strength)
    pair = data.groupby(["account_id", "merchant_id"])["amount"].transform("count")

    data["acc_freq"] = acc_freq
    data["acc_mean"] = acc_mean
    data["merch_freq"] = merch_freq
    data["pair_strength"] = pair

    data["log_amount"] = data["amount"].apply(lambda x: __import__("math").log(x+1))

    return data
