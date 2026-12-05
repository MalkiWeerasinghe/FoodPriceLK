"""
FoodPrice LK - next week's essential food prices and household basket cost
for Colombo, Sri Lanka.

Run locally:   streamlit run app.py
Data source:   Department of Census and Statistics (DCS), Sri Lanka -
               "Open Market Weekly Average Retail Prices", Colombo District.

Item pictures: each card shows an emoji icon. To use a photo instead, add
assets/items/<item-slug>.jpg (or .png/.webp), e.g. assets/items/carrot.jpg;
the slug is the item's display name in lower case with non-letters as "-".
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import streamlit as st

from src.model_utils import add_model_features, period_to_date, period_to_label

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
PHOTOS = ROOT / "assets" / "items"

CATEGORY_ORDER = ["Rice", "Staples", "Pulses", "Vegetables", "Leafy Greens", "Onions & Potatoes",
                  "Fruits", "Coconut", "Meat & Eggs", "Fish", "Spices"]
CATEGORY_ICONS = {"Rice": "🍚", "Staples": "🍞", "Pulses": "🫘", "Coconut": "🥥",
                  "Meat & Eggs": "🍗", "Fish": "🐟", "Spices": "🌿", "Onions & Potatoes": "🧅",
                  "Leafy Greens": "🥬", "Fruits": "🍌", "Vegetables": "🥕"}
CARDS_PER_ROW = 4
DEFAULT_HOUSEHOLD = 4          # default quantities are for a household of 4

# unit -> (price label, quantity label, quantity step)
UNITS = {
    "1kg":     ("per kg",            "kg / week",       0.25),
    "1kg pkt": ("per 1kg packet",    "packets / week",  0.25),
    "750ml":   ("per 750ml bottle",  "bottles / week",  0.25),
    "500g":    ("per 500g",          "packs / week",    1.0),
    "450g":    ("per 450g loaf",     "loaves / week",   1.0),
    "425g":    ("per 425g can",      "cans / week",     1.0),
    "each":    ("each",              "pieces / week",   1.0),
    "bunch":   ("per bunch",         "bunches / week",  1.0),
}

st.set_page_config(page_title="FoodPrice LK", page_icon="🛒", layout="wide")

st.markdown("""
<style>
/* Summary bar stays visible while scrolling through the item cards */
.st-key-summary {
    position: sticky; top: 3.75rem; z-index: 50;
    background: var(--background-color, #ffffff);
    padding: 0.4rem 0 0.2rem 0; border-bottom: 1px solid rgba(49,51,63,0.12);
}
.item-icon  { font-size: 3.2rem; line-height: 1.1; text-align: center; margin: 0.2rem 0 0.4rem 0; }
.item-name  { font-weight: 600; font-size: 1.02rem; min-height: 2.6em; line-height: 1.25; }
.item-unit  { color: #6c757d; font-size: 0.85rem; }
.item-price { font-size: 0.95rem; margin: 0.35rem 0 0.1rem 0; }
.item-pred  { font-size: 0.95rem; }
.up   { color: #c1121f; font-weight: 600; }
.down { color: #2a9d8f; font-weight: 600; }
.flat { color: #6c757d; font-weight: 600; }
.badge { background: #fde8eb; color: #c1121f; border-radius: 0.6rem; padding: 0 0.45rem;
         font-size: 0.72rem; font-weight: 600; margin-left: 0.3rem; }
</style>
""", unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# Loading and prediction (cached)
# ----------------------------------------------------------------------------

@st.cache_resource
def load_model():
    meta = json.loads((MODELS / "model_meta.json").read_text(encoding="utf-8"))
    boosters = {}
    if "lightgbm" in meta["files"]:
        boosters["lightgbm"] = lgb.Booster(model_file=str(MODELS / meta["files"]["lightgbm"]))
    if "catboost" in meta["files"]:
        from catboost import CatBoostRegressor
        boosters["catboost"] = CatBoostRegressor().load_model(str(MODELS / meta["files"]["catboost"]))
    return meta, boosters


@st.cache_data
def load_data():
    items = pd.DataFrame(json.loads((DATA / "basket.json").read_text(encoding="utf-8")))
    history = pd.read_csv(DATA / "clean_weekly_prices.csv", parse_dates=["date"])
    features = pd.read_csv(DATA / "features.csv")
    metrics = json.loads((REPORTS / "metrics.json").read_text(encoding="utf-8"))
    test_pred = pd.read_csv(REPORTS / "test_predictions.csv")
    return items, history, features, metrics, test_pred


@st.cache_data
def predict_next_week(_meta, features: pd.DataFrame) -> pd.DataFrame:
    """Predict the period after the latest report for every item."""
    _, boosters = load_model()
    latest = features[features.period == features.period.max()]
    latest = latest[latest.price.notna()]
    X = add_model_features(latest, _meta["categories"])[_meta["features"]]
    y = np.mean([b.predict(X) for b in boosters.values()], axis=0)
    out = latest[["item", "unit", "period", "price"]].copy()
    out["pred_price"] = out.price * np.exp(y)
    out["pred_change_pct"] = (np.exp(y) - 1) * 100
    return out.reset_index(drop=True)


@st.cache_data
def error_bands(test_pred: pd.DataFrame, model_col: str) -> pd.DataFrame:
    """Typical prediction error per category on the 2026 test weeks
    (10th-90th percentile of actual / predicted), used as a likely range."""
    r = np.log(test_pred.target_price / test_pred[model_col])
    q = r.groupby(test_pred.category).quantile([0.1, 0.9]).unstack()
    q.columns = ["lo", "hi"]
    return np.exp(q)


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


# Variants without their own photo reuse the base item's photo.
PHOTO_FALLBACK = {
    "coconut-large": "coconut", "coconut-medium": "coconut", "coconut-small": "coconut",
    "eggs-brown": "eggs", "eggs-white": "eggs",
    "mysore-dhal-large": "mysore-dhal", "mysore-dhal-medium": "mysore-dhal",
    "mysore-dhal-small": "mysore-dhal",
    "chicken-broiler-frozen": "chicken", "potatoes-local": "potatoes",
    "red-raw-rice-no-1": "red-raw-rice", "samba-rice-no-1": "samba-rice",
}


def find_photo(name: str) -> Path | None:
    s = slug(name)
    for candidate in (s, PHOTO_FALLBACK.get(s)):
        if candidate is None:
            continue
        for ext in ("jpg", "jpeg", "png", "webp"):
            p = PHOTOS / f"{candidate}.{ext}"
            if p.exists():
                return p
    return None


def rs(x: float) -> str:
    return f"Rs {x:,.0f}" if abs(x) >= 100 else f"Rs {x:,.2f}"


def change_html(pct: float) -> str:
    if pct > 0.05:
        return f"<span class='up'>▲ {pct:.1f}%</span>"
    if pct < -0.05:
        return f"<span class='down'>▼ {abs(pct):.1f}%</span>"
    return "<span class='flat'>● 0.0%</span>"


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------

meta, _ = load_model()
items, history, features, metrics, test_pred = load_data()
pred = predict_next_week(meta, features).merge(
    items[["item", "display_name", "category", "icon", "default_qty", "in_default_basket"]], on="item")
bands = error_bands(test_pred, f"pred_{meta['kind']}")
pred["low"] = pred.pred_price * pred.category.map(bands.lo)
pred["high"] = pred.pred_price * pred.category.map(bands.hi)
pred["key"] = "qty_" + pred.display_name.map(slug)
pred["step"] = pred.unit.map(lambda u: UNITS.get(u, ("", "", 1.0))[2])
pred["cat_order"] = pred.category.map({c: i for i, c in enumerate(CATEGORY_ORDER)})
pred = pred.sort_values(["cat_order", "in_default_basket", "display_name"],
                        ascending=[True, False, True]).reset_index(drop=True)

latest_period = int(pred.period.iloc[0])
this_week = period_to_label(latest_period)
next_week = period_to_label(latest_period + 1)
next_date = period_to_date(latest_period + 1)


# ----------------------------------------------------------------------------
# Quantities (kept in session state; 0 = not in basket)
# ----------------------------------------------------------------------------

def snap(x: float, step: float) -> float:
    """Round to the item's step; a positive amount never rounds down to 0."""
    v = round(x / step) * step
    return float(step if (x > 0 and v == 0) else v)


def default_quantities(household: int):
    for r in pred.itertuples():
        st.session_state[r.key] = snap(r.default_qty * household / DEFAULT_HOUSEHOLD, r.step)


def on_household_change():
    new, old = st.session_state.household, st.session_state.household_prev
    for r in pred.itertuples():
        st.session_state[r.key] = snap(st.session_state[r.key] * new / old, r.step)
    st.session_state.household_prev = new


def clear_basket():
    for k in pred.key:
        st.session_state[k] = 0.0


if "household_prev" not in st.session_state:
    st.session_state.household = DEFAULT_HOUSEHOLD
    st.session_state.household_prev = DEFAULT_HOUSEHOLD
    default_quantities(DEFAULT_HOUSEHOLD)

pred["qty"] = [float(st.session_state[k]) for k in pred.key]
basket = pred[pred.qty > 0]
now_total = float((basket.qty * basket.price).sum())
next_total = float((basket.qty * basket.pred_price).sum())
low_total = float((basket.qty * basket.low).sum())
high_total = float((basket.qty * basket.high).sum())


# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------

with st.sidebar:
    st.header("🏠 Household")
    st.slider("Household size (people)", 1, 10, key="household", on_change=on_household_change,
              help="Quantities are scaled when you change the household size.")
    c1, c2 = st.columns(2)
    c1.button("↺ Default basket", width="stretch",
              on_click=lambda: default_quantities(st.session_state.household),
              help="Reset to the 25 essential items with typical quantities.")
    c2.button("✕ Clear all", width="stretch", on_click=clear_basket)
    st.divider()
    st.caption(f"Latest DCS report: **{this_week}**  \nPredicting: **{next_week}** "
               f"(week of {next_date:%d %b %Y})")
    st.caption("Prices: open-market averages, main markets in Colombo District "
               "(Department of Census and Statistics).")


# ----------------------------------------------------------------------------
# Header + summary bar
# ----------------------------------------------------------------------------

st.title("🛒 FoodPrice LK")
st.caption(f"Next week's food prices in Colombo ({next_week}, week of {next_date:%d %B %Y}) "
           f"and what your weekly basket will cost.")

with st.container(key="summary"):
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(f"🧺 Items in basket", f"{len(basket)}")
    c2.metric(f"Cost now ({this_week})", rs(now_total))
    c3.metric(f"Predicted next week", rs(next_total),
              delta=(f"{next_total - now_total:+,.0f} Rs ({(next_total / now_total - 1) * 100:+.1f}%)"
                     if now_total else None),
              delta_color="inverse")
    c4.metric("Likely range next week", f"{rs(low_total)} – {rs(high_total)}" if now_total else "–",
              help="From the model's typical errors on unseen 2026 weeks (10th–90th percentile "
                   "by category): real prices fell inside each item's range about 80% of the time.")

tab_build, tab_basket, tab_trends, tab_movers, tab_model = st.tabs(
    ["🛍️ Choose items", f"🧾 My basket ({len(basket)})", "📈 Price trends",
     "🔥 Biggest movers", "ℹ️ About"])


# ----------------------------------------------------------------------------
# Tab: choose items (category tabs with item cards)
# ----------------------------------------------------------------------------

def item_card(r):
    price_lbl, qty_lbl, step = UNITS.get(r.unit, (r.unit, "units / week", 1.0))
    with st.container(border=True):
        photo = find_photo(r.display_name)
        if photo:
            st.image(str(photo), width="stretch")
        else:
            st.markdown(f"<div class='item-icon'>{r.icon}</div>", unsafe_allow_html=True)
        badge = "<span class='badge'>essential</span>" if r.in_default_basket else ""
        st.markdown(
            f"<div class='item-name'>{r.display_name}{badge}</div>"
            f"<div class='item-unit'>{price_lbl}</div>"
            f"<div class='item-price'>Now: <b>{rs(r.price)}</b></div>"
            f"<div class='item-pred'>Next week: <b>{rs(r.pred_price)}</b> "
            f"{change_html(r.pred_change_pct)}</div>",
            unsafe_allow_html=True)
        st.number_input(qty_lbl, min_value=0.0, max_value=100.0, step=step, format="%g", key=r.key)


with tab_build:
    cats = [c for c in CATEGORY_ORDER if c in set(pred.category)]
    counts = basket.category.value_counts()
    cat_tabs = st.tabs([f"{CATEGORY_ICONS.get(c, '')} {c}" + (f" ({counts[c]})" if c in counts else "")
                        for c in cats])
    for cat, tab in zip(cats, cat_tabs):
        with tab:
            rows = pred[pred.category == cat]
            for start in range(0, len(rows), CARDS_PER_ROW):
                cols = st.columns(CARDS_PER_ROW)
                for col, r in zip(cols, rows.iloc[start:start + CARDS_PER_ROW].itertuples()):
                    with col:
                        item_card(r)


# ----------------------------------------------------------------------------
# Tab: my basket
# ----------------------------------------------------------------------------

with tab_basket:
    if basket.empty:
        st.info("Your basket is empty. Add items in **🛍️ Choose items**, or press "
                "**↺ Default basket** in the sidebar.")
    else:
        b = basket.assign(
            item_lbl=basket.icon + " " + basket.display_name,
            unit_lbl=basket.unit.map(lambda u: UNITS.get(u, (u,))[0]),
            cost_now=basket.qty * basket.price,
            cost_next=basket.qty * basket.pred_price,
        )
        st.dataframe(
            b[["item_lbl", "category", "qty", "unit_lbl", "price", "pred_price", "pred_change_pct",
               "cost_now", "cost_next"]],
            column_config={
                "item_lbl": "Item", "category": "Category",
                "qty": st.column_config.NumberColumn("Qty / week", format="%g"),
                "unit_lbl": "Unit",
                "price": st.column_config.NumberColumn("Price now", format="Rs %.2f"),
                "pred_price": st.column_config.NumberColumn("Price next week", format="Rs %.2f"),
                "pred_change_pct": st.column_config.NumberColumn("Change", format="%+.1f%%"),
                "cost_now": st.column_config.NumberColumn("Cost now", format="Rs %.0f"),
                "cost_next": st.column_config.NumberColumn("Cost next week", format="Rs %.0f"),
            },
            hide_index=True, width="stretch")

        c1, c2 = st.columns([2, 1])
        with c1:
            st.subheader("Where the money goes next week")
            cat_cost = b.groupby("category").cost_next.sum().sort_values(ascending=False)
            st.bar_chart(cat_cost, horizontal=True, x_label="Rs per week", y_label="",
                         color="#d1495b")
        with c2:
            st.subheader("Monthly estimate")
            st.metric("Food cost per month (× 4.33 weeks)", rs(next_total * 4.33))
            st.metric("Per person per week", rs(next_total / st.session_state.household))
            st.download_button(
                "⬇️ Download basket (CSV)",
                b[["display_name", "category", "qty", "unit", "price", "pred_price", "cost_now",
                   "cost_next"]].round(2).to_csv(index=False).encode("utf-8"),
                file_name=f"foodprice_basket_{next_week}.csv", mime="text/csv", width="stretch")


# ----------------------------------------------------------------------------
# Tab: price trends
# ----------------------------------------------------------------------------

with tab_trends:
    options = pred.sort_values("display_name")
    labels = (options.icon + " " + options.display_name).tolist()
    first = basket.iloc[0] if not basket.empty else pred.iloc[0]
    sel = st.selectbox("Item", labels, index=labels.index(f"{first.icon} {first.display_name}"))
    row = options.iloc[labels.index(sel)]
    years = st.slider("Show last N years", 1, 7, 3)

    h = history[history.item == row["item"]].sort_values("date")
    h = h[h.date >= h.date.max() - pd.DateOffset(years=years)]
    chart = pd.DataFrame({"Actual price": h.set_index("date").price})
    nxt = pd.DataFrame({"Predicted next week": [row.price, row.pred_price]},
                       index=[h.date.max(), next_date])
    st.line_chart(chart.join(nxt, how="outer"),
                  y_label=f"Rs {UNITS.get(row.unit, (row.unit,))[0]}", color=["#2b2d42", "#d1495b"])

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(f"Now ({this_week})", rs(row.price))
    c2.metric(f"Predicted ({next_week})", rs(row.pred_price),
              delta=f"{row.pred_change_pct:+.1f}%", delta_color="inverse")
    c3.metric("Likely range", f"{rs(row.low)} – {rs(row.high)}")
    yr = h[h.date <= h.date.max() - pd.DateOffset(years=1)].tail(1)
    if len(yr):
        c4.metric("One year ago", rs(float(yr.price.iloc[0])),
                  delta=f"{(row.price / float(yr.price.iloc[0]) - 1) * 100:+.1f}% since",
                  delta_color="off")


# ----------------------------------------------------------------------------
# Tab: biggest predicted movers
# ----------------------------------------------------------------------------

with tab_movers:
    st.markdown(f"Predicted change from **{this_week}** to **{next_week}** for all {len(pred)} items.")
    cat = st.selectbox("Category", ["All"] + CATEGORY_ORDER)
    m = pred if cat == "All" else pred[pred.category == cat]
    m = m.assign(item_lbl=m.icon + " " + m.display_name).sort_values("pred_change_pct")
    show = m[["item_lbl", "category", "price", "pred_price", "pred_change_pct"]]
    cfg = {
        "item_lbl": "Item", "category": "Category",
        "price": st.column_config.NumberColumn("Now", format="Rs %.2f"),
        "pred_price": st.column_config.NumberColumn("Predicted", format="Rs %.2f"),
        "pred_change_pct": st.column_config.NumberColumn("Change", format="%+.1f%%"),
    }
    c1, c2 = st.columns(2)
    c1.subheader("📈 Expected to rise")
    c1.dataframe(show.iloc[::-1].head(10), column_config=cfg, hide_index=True, width="stretch")
    c2.subheader("📉 Expected to fall")
    c2.dataframe(show.head(10), column_config=cfg, hide_index=True, width="stretch")


# ----------------------------------------------------------------------------
# Tab: about
# ----------------------------------------------------------------------------

with tab_model:
    t = metrics["test"]
    chosen_name = metrics["chosen_model"]
    st.markdown(f"""
**Data.** Weekly average retail prices from the Department of Census and Statistics
(DCS) reports for main markets in the Colombo District, Jan 2020 – {this_week}
({history.period.nunique()} weeks, {history["item"].nunique()} items), extracted from the
published PDF reports.

**Model.** A single **{chosen_name.title()}** gradient-boosting model for all items predicts
next week's *relative* price change from the last 1–48 weeks of prices, rolling averages
and volatility, market-wide and category-wide momentum, the week's price range, and the
calendar (month, New Year, December). Hyperparameters were tuned with Optuna using
expanding-window time-series cross-validation.

**Accuracy on unseen 2026 weeks** (model trained only on 2020–2025):
""")
    rows = [("Naive: next week = this week", "naive"), ("Ridge regression (baseline)", "ridge"),
            (f"{chosen_name.title()} (this app)", chosen_name)]
    acc = pd.DataFrame([{
        "Model": label,
        "Avg error (Rs)": t[k]["MAE_Rs"],
        "Avg error (%)": t[k]["MAPE_pct"],
        "vs naive (MASE)": t[k]["MASE"],
        "Up/down correct": (f"{t[k]['direction_acc_pct']:.0f}%"
                            if t[k]["direction_acc_pct"] is not None else "–"),
    } for label, k in rows])
    st.dataframe(acc, hide_index=True, width="stretch",
                 column_config={"Avg error (Rs)": st.column_config.NumberColumn(format="%.2f"),
                                "Avg error (%)": st.column_config.NumberColumn(format="%.2f%%"),
                                "vs naive (MASE)": st.column_config.NumberColumn(format="%.3f")})
    bm = metrics["test_basket"]
    st.markdown(f"For the default 25-item basket, the predicted weekly total was off by "
                f"**{bm['basket_MAPE_pct']:.2f}%** on average (naive: {bm['naive_basket_MAPE_pct']:.2f}%).")

    c1, c2 = st.columns(2)
    if (REPORTS / "basket_total_test.png").exists():
        c1.image(str(REPORTS / "basket_total_test.png"), caption="Basket cost: actual vs predicted, 2026")
    if (REPORTS / "feature_importance.png").exists():
        c2.image(str(REPORTS / "feature_importance.png"), caption="What the model relies on")

    st.markdown("""
**Limitations.** Prices are Colombo open-market averages and may differ elsewhere in
Sri Lanka. Weekly food prices are close to a random walk, so the model improves on
"same as last week" only modestly; sudden shocks (floods, import bans, fuel price
changes) cannot be foreseen from past prices. Default basket quantities are
illustrative assumptions, not official consumption weights.

*Source: Department of Census and Statistics, Sri Lanka — statistics.gov.lk.
This is a student project, not an official DCS product.*
""")
