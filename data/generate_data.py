"""
generate_data.py - creates a realistic, synthetic credit-card transaction dataset.

WHY SYNTHETIC DATA?
The famous Kaggle dataset needs a manual download and its columns (V1..V28) are
anonymised, so they are hard to explain in an interview. Here we create
human-readable columns instead, so the project runs "out of the box".

HOW IT WORKS
Real fraud is rare (~0.2% - 2% of transactions) and behaves differently from normal
purchases: bigger amounts, night-time, far from home, online, no chip/PIN, many
transactions in a short time. We generate each class from different random
distributions that mimic this. A slice of the fraud is made "stealthy"
(looks normal) so the problem is NOT trivially easy - just like real life.

Run it directly:   python data/generate_data.py
(train.py also calls it automatically if transactions.csv is missing.)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Make "import config" work when this file is run from any folder
sys.path.append(str(Path(__file__).resolve().parents[1]))
from config import DATA_PATH, FEATURES, TARGET  # noqa: E402


def generate_transactions(n_samples=50_000, fraud_rate=0.015, seed=42) -> pd.DataFrame:
    """Return a DataFrame of synthetic transactions with `fraud_rate` fraud."""
    rng = np.random.default_rng(seed)  # fixed seed -> same data every run (reproducible)

    n_fraud = int(n_samples * fraud_rate)
    n_legit = n_samples - n_fraud

    # ---------------- LEGITIMATE transactions ----------------
    # Amounts are right-skewed: many small purchases, a few big ones -> log-normal
    legit = pd.DataFrame({
        "amount": rng.lognormal(mean=3.6, sigma=0.9, size=n_legit),
        # Most people shop in daytime / evening (hours 8-22)
        "hour": rng.choice(24, size=n_legit,
                           p=_hour_probs(night_weight=0.03)),
        "distance_from_home_km": rng.exponential(scale=8, size=n_legit),
        "distance_from_last_txn_km": rng.exponential(scale=4, size=n_legit),
        # Close to 1.0 means "a typical purchase for this customer"
        "ratio_to_median_purchase": rng.lognormal(mean=0.0, sigma=0.5, size=n_legit),
        "txn_count_last_24h": rng.poisson(lam=2, size=n_legit),
        "is_online": rng.binomial(1, 0.30, size=n_legit),
        "used_chip": rng.binomial(1, 0.75, size=n_legit),
        "used_pin": rng.binomial(1, 0.55, size=n_legit),
        "is_foreign": rng.binomial(1, 0.03, size=n_legit),
        TARGET: 0,
    })

    # ---------------- FRAUDULENT transactions ----------------
    fraud = pd.DataFrame({
        "amount": rng.lognormal(mean=5.0, sigma=1.1, size=n_fraud),
        # Fraudsters are more active at night (0-5 AM)
        "hour": rng.choice(24, size=n_fraud,
                           p=_hour_probs(night_weight=0.45)),
        "distance_from_home_km": rng.exponential(scale=150, size=n_fraud),
        "distance_from_last_txn_km": rng.exponential(scale=120, size=n_fraud),
        "ratio_to_median_purchase": rng.lognormal(mean=1.6, sigma=0.7, size=n_fraud),
        "txn_count_last_24h": rng.poisson(lam=6, size=n_fraud),
        "is_online": rng.binomial(1, 0.70, size=n_fraud),
        "used_chip": rng.binomial(1, 0.25, size=n_fraud),
        "used_pin": rng.binomial(1, 0.10, size=n_fraud),
        "is_foreign": rng.binomial(1, 0.35, size=n_fraud),
        TARGET: 1,
    })

    # Make ~15% of fraud "stealthy": copy normal-looking behaviour for the
    # numeric columns. This stops the models from reaching a fake-perfect score.
    n_stealth = int(0.15 * n_fraud)
    stealth_idx = rng.choice(n_fraud, size=n_stealth, replace=False)
    for col in ["amount", "distance_from_home_km", "distance_from_last_txn_km",
                "ratio_to_median_purchase", "txn_count_last_24h"]:
        fraud.loc[stealth_idx, col] = legit[col].sample(
            n_stealth, random_state=seed).to_numpy()

    df = pd.concat([legit, fraud], ignore_index=True)

    # ---------------- Clean-up so the data makes sense ----------------
    df["amount"] = df["amount"].clip(1, 20_000).round(2)
    df["distance_from_home_km"] = df["distance_from_home_km"].clip(0, 5_000).round(1)
    df["distance_from_last_txn_km"] = df["distance_from_last_txn_km"].clip(0, 5_000).round(1)
    df["ratio_to_median_purchase"] = df["ratio_to_median_purchase"].clip(0.05, 50).round(2)
    df["txn_count_last_24h"] = df["txn_count_last_24h"].clip(0, 30)

    # Online purchases have no physical card, so no chip and no PIN
    online = df["is_online"] == 1
    df.loc[online, ["used_chip", "used_pin"]] = 0
    # A PIN can only be entered if the chip was used
    df.loc[df["used_chip"] == 0, "used_pin"] = 0

    # Shuffle so fraud rows are not all at the bottom of the file
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    return df[FEATURES + [TARGET]]


def _hour_probs(night_weight: float) -> np.ndarray:
    """Probability of each hour 0..23. `night_weight` = share of traffic at 0-5 AM."""
    night = np.arange(24) < 6
    probs = np.where(night, night_weight / 6, (1 - night_weight) / 18)
    return probs / probs.sum()  # make sure they add up to exactly 1


def main():
    df = generate_transactions()
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATA_PATH, index=False)
    print(f"Saved {len(df):,} transactions to {DATA_PATH}")
    print(df[TARGET].value_counts().rename({0: "legitimate", 1: "fraud"}))


if __name__ == "__main__":
    main()
