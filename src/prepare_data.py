"""
Clean the extracted DCS weekly prices and build model features.

Input : data/processed/weekly_prices.csv        (from src/extract_prices.py)
Output: data/processed/clean_weekly_prices.csv  cleaned basket prices  -> publish this
        data/processed/features.csv             model-ready features   -> for training
        data/processed/basket.json              basket items + default quantities (for the app)

Pipeline
    load_raw()          read extracted prices
    select_items()      keep food items with >=95% coverage and a fixed unit
    regularise_weeks()  one row per item per reporting period (no missing periods)
    handle_missing()    fill gaps, recording where every value came from
    flag_outliers()     mark sudden spike-and-revert weeks (kept, not changed)
    save_clean()
    build_features()    lags, rolling statistics, calendar features, target
    save_features()

About the time axis: DCS publishes 4 reports per month (W1..W4), so a
"period" is (year, month, week) and there are exactly 48 periods per year.
`period` is a running integer index; W1..W4 are dated the 7th/14th/21st/28th.

Usage:
    python src/prepare_data.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"

# ----------------------------------------------------------------------------
# Item selection
# ----------------------------------------------------------------------------
# MODEL ITEMS (chosen automatically): every food item that has a price in at
# least MIN_COVERAGE of all reports and the same unit throughout. This drops
# items whose brand / pack size changed (milk powders, Lactogen) and items
# that are mostly missing (e.g. local big onions, imported rice varieties).
MIN_COVERAGE = 0.95
NON_FOOD = ("Betel Leaves", "Arecanuts")

# DEFAULT BASKET: essentials a typical Sri Lankan household buys weekly; the
# app starts from this list and users can add any other model item.
# `qty` = default weekly quantity for a household of four, in multiples of the
# item's unit. Quantities are project assumptions (not official DCS weights).
DEFAULT_BASKET = [
    # item                        display name              qty
    ("Samba - (Average)",         "Samba rice",             3),
    ("Nadu - White",              "Nadu rice (white)",      3),
    ("Raw Red - (Average)",       "Red raw rice",           2),
    ("Wheat Flour",               "Wheat flour",            1),
    ("Bread",                     "Bread (450g loaf)",      3),
    ("Sugar",                     "Sugar",                  1),
    ("Salt",                      "Salt (1kg packet)",      0.25),
    ("Mysore Dhall - (Average)",  "Mysore dhal",            1),
    ("Green Gram - Average",      "Green gram",             0.25),
    ("Coconut - Average",         "Coconut",                7),
    ("Coconut Oil",               "Coconut oil (750ml)",    0.5),
    ("Egg - (Average)",           "Eggs",                   10),
    ("Chicken - Fresh",           "Chicken",                1),
    ("Fresh Fish - Salaya",       "Fish - Salaya",          1),
    ("Dried Fish - Spratts",      "Dried sprats",           0.25),
    ("Tin Fish",                  "Tin fish (425g)",        1),
    ("B.Onions - Imported",       "Big onions",             0.5),
    ("Red Onions - Average",      "Red onions",             0.5),
    ("Potatoes - Imported",       "Potatoes",               1),
    ("Tomatoe - No 1.",           "Tomatoes",               0.5),
    ("Carrot",                    "Carrot",                 0.5),
    ("Beans - Green",             "Green beans",            0.5),
    ("Green Chillies",            "Green chillies",         0.25),
    ("Red Pumpkin",               "Pumpkin",                1),
    ("Dried Chillies - No 1.",    "Dried chillies",         0.25),
]

# Category of each item, by name prefix (first match wins; default Vegetables).
CATEGORY_RULES = [
    ("Rice",              ("Samba", "Nadu", "Raw Red", "Raw White")),
    ("Staples",           ("Wheat Flour", "Bread", "Sugar", "Salt")),
    ("Pulses",            ("Mysore Dhall", "Green Gram", "Cowpea", "Kadalai")),
    ("Coconut",           ("Coconut",)),
    ("Meat & Eggs",       ("Beef", "Mutton", "Pork", "Chicken", "Egg")),
    ("Fish",              ("Fresh Fish", "Dried Fish", "Tin Fish", "Maldive Fish")),
    ("Spices",            ("Dried Chillies", "Corriander", "Pepper", "Turmeric", "Garlic",
                           "Cummin", "Fennel", "Mustard", "Mathe", "Cinnamon", "Gorakka",
                           "Tamarind")),
    ("Onions & Potatoes", ("B.Onions", "Red Onions", "Potatoes")),
    ("Leafy Greens",      ("Gotukola", "Kankun", "Kathurumurunga", "Kohila Leaves",
                           "Mukunuwenna", "Nivithi", "Sarana", "Thampala")),
    ("Fruits",            ("Sour Plantain", "Anamalu", "Kolikuttu", "Papaw", "Pineapple")),
]


def category_of(item: str) -> str:
    for cat, prefixes in CATEGORY_RULES:
        if item.startswith(prefixes):
            return cat
    return "Vegetables"


# Readable names for the app (DCS labels keep their original spelling in the
# `item` column). Default-basket items use the names in DEFAULT_BASKET.
NICE_NAMES = {
    "Ash Plantain": "Ash plantain", "Ash Pumpkin": "Ash pumpkin", "Bandakka": "Bandakka (okra)",
    "BeetRoot": "Beetroot", "Bitter Guard": "Bitter gourd", "Cabbagge Seed": "Cabbage",
    "Knol Khol": "Knol khol", "Kohila Yams": "Kohila yams", "Long Beans": "Long beans",
    "Raddish": "Radish", "Snake Gourd": "Snake gourd", "Vetakolu": "Vetakolu (ridge gourd)",
    "Kohila Leaves": "Kohila leaves", "Nivithi": "Nivithi (spinach, 500g)",
    "Papaw": "Papaya", "Sour Plantain": "Sour plantain (banana)", "Anamalu": "Anamalu (banana)",
    "Kolikuttu": "Kolikuttu (banana)",
    "Coconut (Large)": "Coconut (large)", "Coconut (Medium)": "Coconut (medium)",
    "Coconut (small)": "Coconut (small)",
    "Chicken - Broiler": "Chicken (broiler, frozen)", "Egg - Red": "Eggs (brown)",
    "Egg - White": "Eggs (white)",
    "Dried Fish - Katta": "Dried fish - Katta", "Dried Fish - Salaya - Average": "Dried fish - Salaya",
    "Maldive Fish": "Maldive fish",
    "Corriander": "Coriander", "Cummin Seed": "Cumin seed", "Fennel Seed": "Fennel seed",
    "Mathe Seed": "Fenugreek (uluhal)", "Pepper - Powder": "Pepper powder",
    "Turmeric - Powder": "Turmeric powder",
    "Potatoes - Local": "Potatoes (local)", "Potatoes - Imported": "Potatoes (imported)",
    "Cowpea Whole - Average": "Cowpea", "Kadalai - Average": "Kadala (chickpea)",
    "Mysore Dhall - No 1.(Large)": "Mysore dhal (large)",
    "Mysore Dhall - No 2.(Medium)": "Mysore dhal (medium)",
    "Mysore Dhall - No 3.(Small)": "Mysore dhal (small)",
    "Nadu - Red": "Nadu rice (red)", "Raw Red - No 1.": "Red raw rice (no. 1)",
    "Raw White": "White raw rice", "Samba - No 1.": "Samba rice (no. 1)",
}
def nice_name(item: str) -> str:
    if item in NICE_NAMES:
        return NICE_NAMES[item]
    if item.startswith("Fresh Fish - "):            # "Fresh Fish - Paraw" -> "Fish - Paraw"
        return "Fish - " + item.removeprefix("Fresh Fish - ")
    return item


# Icon for each item in the app (emoji); falls back to the category icon.
CATEGORY_ICONS = {
    "Rice": "🍚", "Staples": "🍞", "Pulses": "🫘", "Coconut": "🥥", "Meat & Eggs": "🍗",
    "Fish": "🐟", "Spices": "🌿", "Onions & Potatoes": "🧅", "Leafy Greens": "🥬",
    "Fruits": "🍌", "Vegetables": "🥕",
}
ICONS = {
    "Bread": "🍞", "Wheat Flour": "🌾", "Sugar": "🍬", "Salt": "🧂",
    "Coconut Oil": "🫙",
    "Beef": "🥩", "Mutton": "🍖", "Pork": "🥓", "Chicken - Fresh": "🍗", "Chicken - Broiler": "🍗",
    "Egg - (Average)": "🥚", "Egg - Red": "🥚", "Egg - White": "🥚",
    "Fresh Fish - Prawns": "🦐", "Tin Fish": "🥫", "Dried Fish - Katta": "🐠",
    "Dried Fish - Spratts": "🐠", "Dried Fish - Salaya - Average": "🐠",
    "Dried Chillies - No 1.": "🌶️", "Garlic": "🧄", "Cinnamon": "🪵",
    "Potatoes - Local": "🥔", "Potatoes - Imported": "🥔",
    "Papaw": "🍈", "Pineapple": "🍍",
    "Ash Plantain": "🍌", "Ash Pumpkin": "🍈", "Red Pumpkin": "🎃", "Bandakka": "🫛",
    "Beans - Green": "🫛", "Long Beans": "🫛", "BeetRoot": "🍠", "Bitter Guard": "🥒",
    "Brinjal": "🍆", "Cabbagge Seed": "🥬", "Capsicum": "🫑", "Carrot": "🥕",
    "Cucumber": "🥒", "Green Chillies": "🌶️", "Knol Khol": "🥬", "Kohila Yams": "🍠",
    "Leeks": "🌱", "Limes": "🍋", "Raddish": "🌱", "Snake Gourd": "🥒",
    "Tomatoe - No 1.": "🍅", "Vetakolu": "🥒",
}


def icon_of(item: str, category: str) -> str:
    return ICONS.get(item, CATEGORY_ICONS.get(category, "🛒"))

# Forward-fill at most this many consecutive periods; longer gaps stay empty.
MAX_FFILL = 4

# Spike-and-revert rule: price moves by more than SPIKE (log change ~ 42%)
# and the next period moves back by more than REVERT in the other direction.
SPIKE, REVERT = 0.35, 0.25

# Weeks used for lag / rolling features (in reporting periods).
LAGS = [1, 2, 3, 4, 8, 12]
ROLL = [4, 12]


# ----------------------------------------------------------------------------
# Cleaning
# ----------------------------------------------------------------------------

PRICE_COLS = ["price", "price_prev_week", "price_last_year", "price_min", "price_max"]


def load_raw(path: Path = PROCESSED / "weekly_prices.csv") -> pd.DataFrame:
    """Read extracted prices. DCS sometimes prints 0.00 for "not available";
    weekly_prices.csv keeps values as printed, here a zero price becomes missing."""
    df = pd.read_csv(path, parse_dates=["date"])
    df[PRICE_COLS] = df[PRICE_COLS].mask(df[PRICE_COLS] <= 0)
    return df


def period_index(year, month, week):
    """Running index of DCS reporting periods: 48 per year (12 months x W1..W4)."""
    return (year - 2000) * 48 + (month - 1) * 4 + (week - 1)


def select_items(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep the model items. Returns (prices, items table)."""
    n_reports = df.date.nunique()
    stats = df.groupby("item").agg(coverage=("price", "count"), n_units=("unit", "nunique"))
    stats["coverage"] /= n_reports
    eligible = stats[(stats.coverage >= MIN_COVERAGE) & (stats.n_units == 1)
                     & ~stats.index.str.startswith(NON_FOOD)].index

    basket = pd.DataFrame(DEFAULT_BASKET, columns=["item", "display_name", "default_qty"])
    not_ok = set(basket.item) - set(eligible)
    if not_ok:
        raise ValueError(f"default basket items not eligible for modelling: {sorted(not_ok)}")

    items = pd.DataFrame({"item": sorted(eligible)})
    items = items.merge(basket, on="item", how="left")
    items["in_default_basket"] = items.default_qty.notna()
    items["display_name"] = items.display_name.fillna(items.item.map(nice_name))
    items["default_qty"] = items.default_qty.fillna(0)
    items["category"] = items.item.map(category_of)
    items["icon"] = [icon_of(i, c) for i, c in zip(items.item, items.category)]
    items["coverage"] = items.item.map(stats.coverage).round(3)
    return df[df.item.isin(eligible)].copy(), items


def regularise_weeks(df: pd.DataFrame) -> pd.DataFrame:
    """Full grid: every model item x every period from first to last report.

    Periods with no published report (7 in 2020-2026, mostly the April New
    Year week) appear as rows with empty prices, so lags are always exactly
    N periods back.
    """
    df = df.assign(period=period_index(df.year, df.month, df.week))
    periods = np.arange(df.period.min(), df.period.max() + 1)
    grid = pd.MultiIndex.from_product([sorted(df.item.unique()), periods],
                                      names=["item", "period"]).to_frame(index=False)
    grid["year"] = 2000 + grid.period // 48
    grid["month"] = grid.period % 48 // 4 + 1
    grid["week"] = grid.period % 4 + 1
    grid["date"] = pd.to_datetime(dict(year=grid.year, month=grid.month, day=grid.week * 7))
    keep = ["item", "period", "unit", "price", "price_prev_week", "price_last_year",
            "price_min", "price_max"]
    out = grid.merge(df[keep], on=["item", "period"], how="left")
    out["report_published"] = out.period.isin(df.period.unique())
    out["unit"] = out.groupby("item").unit.transform(lambda s: s.ffill().bfill())
    return out.sort_values(["item", "period"]).reset_index(drop=True)


def handle_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Fill missing prices; `price_source` records how each value was obtained.

    1. observed        - price printed in that week's report
    2. next_report     - missing week, but the following report prints it as
                         "previous week" price (a genuine DCS figure)
    3. forward_fill    - last known price carried forward (max MAX_FFILL periods)
    4. missing         - still empty (gap too long)
    Forward fill only looks backwards, so it never uses future prices.
    """
    df = df.copy()
    df["price_source"] = np.where(df.price.notna(), "observed", None)

    nxt_prev = df.groupby("item").price_prev_week.shift(-1)
    use = df.price.isna() & nxt_prev.notna()
    df.loc[use, "price"] = nxt_prev[use]
    df.loc[use, "price_source"] = "next_report"

    filled = df.groupby("item").price.ffill(limit=MAX_FFILL)
    use = df.price.isna() & filled.notna()
    df.loc[use, "price"] = filled[use]
    df.loc[use, "price_source"] = "forward_fill"

    df["price_source"] = df.price_source.fillna("missing")
    return df


def flag_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """Flag spike-and-revert weeks: a jump > ~42% that mostly reverses the
    next period. These may be data-entry errors OR real supply shocks (e.g.
    vegetable prices after floods), so values are kept unchanged; the flag
    lets the model or analyst decide. The flag uses the next period, so it is
    for analysis only and is not used as a model feature."""
    df = df.copy()
    lr = np.log(df.price).groupby(df.item).diff()
    lr_next = lr.groupby(df.item).shift(-1)
    df["is_spike"] = (lr.abs() > SPIKE) & (lr * lr_next < 0) & (lr_next.abs() > REVERT)
    return df


def save_clean(df: pd.DataFrame, items: pd.DataFrame,
               path: Path = PROCESSED / "clean_weekly_prices.csv") -> pd.DataFrame:
    out = df.merge(items[["item", "category", "display_name", "in_default_basket"]], on="item")
    cols = ["date", "year", "month", "week", "period", "category", "item", "display_name", "unit",
            "price", "price_min", "price_max", "price_source", "is_spike", "report_published",
            "in_default_basket"]
    out = out[cols].sort_values(["item", "period"])
    out.to_csv(path, index=False)
    return out


# ----------------------------------------------------------------------------
# Features
# ----------------------------------------------------------------------------

def build_features(clean: pd.DataFrame) -> pd.DataFrame:
    """One row per item per period. Target = the item's price in the next period.

    Every feature uses only information available at the end of period t
    (prices up to and including t), so there is no look-ahead leakage.
    Rows for the latest period have an empty target: they are the inputs the
    app uses to predict next week's prices.
    """
    df = clean.sort_values(["item", "period"]).copy()
    g = df.groupby("item").price

    df["target_price"] = g.shift(-1)
    df["target_period"] = df.period + 1

    for k in LAGS:
        df[f"lag_{k}"] = g.shift(k)
    df["lag_48"] = g.shift(48)                         # same week last year
    for w in ROLL:
        df[f"roll_mean_{w}"] = g.transform(lambda s: s.rolling(w, min_periods=max(2, w // 2)).mean())
        df[f"roll_std_{w}"] = g.transform(lambda s: s.rolling(w, min_periods=max(2, w // 2)).std())
    df["pct_change_1"] = g.pct_change(1, fill_method=None)
    df["pct_change_4"] = g.pct_change(4, fill_method=None)
    df["pct_change_48"] = g.pct_change(48, fill_method=None)
    df["price_vs_roll12"] = df.price / df.roll_mean_12 - 1
    df["range_spread"] = (df.price_max - df.price_min) / df.price

    # Market-wide momentum: average 1-period change across all basket items.
    df["basket_pct_change_1"] = df.groupby("period").pct_change_1.transform("mean")

    # Calendar features of the period being predicted.
    tgt_month = (df.target_period % 48) // 4 + 1
    df["target_month"] = tgt_month
    df["target_week"] = df.target_period % 4 + 1
    df["month_sin"] = np.sin(2 * np.pi * tgt_month / 12)
    df["month_cos"] = np.cos(2 * np.pi * tgt_month / 12)
    df["is_new_year_month"] = (tgt_month == 4).astype(int)       # Sinhala & Tamil New Year
    df["is_festive_dec"] = (tgt_month == 12).astype(int)
    df["time_index"] = df.period - df.period.min()

    # Market-wide momentum within the item's category.
    df["category_pct_change_1"] = df.groupby(["period", "category"]).pct_change_1.transform("mean")

    df["was_imputed"] = (df.price_source != "observed").astype(int)
    df["item_code"] = df.item.astype("category").cat.codes
    df["category_code"] = df.category.astype("category").cat.codes
    return df


def save_features(df: pd.DataFrame, path: Path = PROCESSED / "features.csv") -> pd.DataFrame:
    front = ["date", "period", "target_period", "item", "item_code", "category", "category_code",
             "unit", "in_default_basket", "price", "target_price"]
    drop = ["display_name", "price_source", "is_spike", "report_published", "year", "month", "week"]
    cols = front + [c for c in df.columns if c not in front + drop]
    out = df[cols]
    out.to_csv(path, index=False)
    return out


def save_items(items: pd.DataFrame, clean: pd.DataFrame,
               path: Path = PROCESSED / "basket.json") -> None:
    """All predictable items for the app; `in_default_basket` marks the 25
    items (with default weekly quantities) the app starts with."""
    units = clean.groupby("item").unit.first()
    out = [dict(item=r.item, display_name=r.display_name, category=r.category, icon=r.icon,
                unit=units[r.item], default_qty=float(r.default_qty),
                in_default_basket=bool(r.in_default_basket))
           for r in items.sort_values(["category", "item"]).itertuples()]
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")


# ----------------------------------------------------------------------------

def main() -> int:
    raw = load_raw()
    prices, items = select_items(raw)
    grid = regularise_weeks(prices)
    filled = handle_missing(grid)
    flagged = flag_outliers(filled)
    clean = save_clean(flagged, items)
    save_items(items, clean)
    feats = save_features(build_features(clean))

    src = clean.price_source.value_counts()
    print(f"Model items      : {clean.item.nunique()} "
          f"({int(items.in_default_basket.sum())} in default basket)")
    print("By category      : " + ", ".join(f"{k}={v}" for k, v in items.category.value_counts().items()))
    print(f"Periods          : {clean.period.nunique()} "
          f"({clean.date.min().date()} to {clean.date.max().date()}), "
          f"{(~clean.drop_duplicates('period').report_published).sum()} without a report")
    print(f"Clean rows       : {len(clean)}  ->  {PROCESSED / 'clean_weekly_prices.csv'}")
    print("Price source     : " + ", ".join(f"{k}={v}" for k, v in src.items()))
    print(f"Spike weeks      : {int(clean.is_spike.sum())} flagged (kept unchanged)")
    trainable = feats.target_price.notna() & feats.lag_12.notna()
    print(f"Feature rows     : {len(feats)} ({trainable.sum()} with target and full lags)"
          f"  ->  {PROCESSED / 'features.csv'}")
    print(f"Basket config    : {PROCESSED / 'basket.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
