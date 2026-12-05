"""
Shared model inputs: used by src/train.py (training) and app.py (prediction),
so both compute features exactly the same way.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

CAT_FEATURES = ["item", "category"]
NUM_FEATURES = [
    "lag_1_r", "lag_2_r", "lag_3_r", "lag_4_r", "lag_8_r", "lag_12_r", "lag_48_r",
    "roll_mean_4_r", "roll_mean_12_r", "roll_std_4_r", "roll_std_12_r",
    "pct_change_1", "pct_change_4", "pct_change_48", "price_vs_roll12",
    "min_r", "max_r", "range_spread",
    "basket_pct_change_1", "category_pct_change_1",
    "target_month", "target_week", "month_sin", "month_cos",
    "is_new_year_month", "is_festive_dec", "was_imputed",
]
FEATURES = CAT_FEATURES + NUM_FEATURES


def add_model_features(df: pd.DataFrame, categories: dict | None = None) -> pd.DataFrame:
    """Add scale-free model inputs to rows of data/processed/features.csv.

    Level features (lagged prices, rolling means, min/max) become log-ratios
    to the current price, so the model works at any price level.
    `categories` fixes the category order (pass the training categories when
    predicting).
    """
    df = df.copy()
    for c in ["lag_1", "lag_2", "lag_3", "lag_4", "lag_8", "lag_12", "lag_48",
              "roll_mean_4", "roll_mean_12"]:
        df[f"{c}_r"] = np.log(df[c] / df.price)
    df["roll_std_4_r"] = df.roll_std_4 / df.price
    df["roll_std_12_r"] = df.roll_std_12 / df.price
    df["min_r"] = np.log(df.price_min / df.price)
    df["max_r"] = np.log(df.price_max / df.price)
    for c in CAT_FEATURES:
        if categories:
            df[c] = pd.Categorical(df[c], categories=categories[c])
        else:
            df[c] = df[c].astype("category")
    return df.replace([np.inf, -np.inf], np.nan)


def period_to_label(period: int) -> str:
    """Running period index -> 'YYYY-MM-Wn' (DCS reporting week)."""
    return f"{2000 + period // 48}-{period % 48 // 4 + 1:02d}-W{period % 4 + 1}"


def period_to_date(period: int) -> pd.Timestamp:
    return pd.Timestamp(year=2000 + period // 48, month=period % 48 // 4 + 1, day=(period % 4 + 1) * 7)
