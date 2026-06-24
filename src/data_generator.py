
import numpy as np
import pandas as pd

def generate_data(n=10000, seed=42):
    rng = np.random.default_rng(seed)

    accounts = rng.integers(0, 800, n)
    merchants = rng.integers(0, 300, n)

    amount = rng.lognormal(3.2, 0.9, n)

    # latent fraud pattern
    fraud_score = (
        (amount > 80).astype(int)
        + (rng.random(n) < 0.03).astype(int)
        + (merchants % 17 == 0).astype(int)
    )

    prob = 1 / (1 + np.exp(-(fraud_score - 1)))
    y = rng.binomial(1, prob)

    df = pd.DataFrame({
        "account_id": accounts,
        "merchant_id": merchants,
        "amount": amount,
        "is_fraud": y
    })
    return df
