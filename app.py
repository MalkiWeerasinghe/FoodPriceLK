"""
FoodPrice LK - next week's essential food prices and household basket cost
for Colombo, Sri Lanka.

Run locally:   streamlit run app.py
Data source:   Department of Census and Statistics (DCS), Sri Lanka -
               "Open Market Weekly Average Retail Prices", Colombo District.
"""

from __future__ import annotations

import json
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

st.set_page_config(page_title="FoodPrice LK", page_icon="🛒", layout="wide")


# ----------------------------------------------------------------------------
# Loading (cached)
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
    by_cat = pd.read_csv(REPORTS / "metrics_by_category.csv")
    test_pred = pd.read_csv(REPORTS / "test_predictions.csv")
    return items, history, features, metrics, by_cat, test_pred


@st.cache_data
def predict_next_week(_meta, features: pd.DataFrame) -> pd.DataFrame:
    """Predict the period after the latest report for every item."""
    _, boosters = load_model()
    latest = features[features.period == features.period.max()]
    latest = latest[latest.price.notna()]
    X = add_model_features(latest, _meta["categories"])[_meta["features"]]
    preds = [b.predict(X) for b in boosters.values()]
    y = np.mean(preds, axis=0)
    out = latest[["item", "category", "unit", "period", "price"]].copy()
    out["pred_price"] = out.price * np.exp(y)
    out["pred_change_pct"] = (np.exp(y) - 1) * 100
    return out.reset_index(drop=True)


@st.cache_data
def error_bands(test_pred: pd.DataFrame, model_col: str) -> pd.DataFrame:
    """Typical prediction error per category on the 2026 test weeks:
    10th-90th percentile of actual / predicted. Used as a likely range."""
    r = np.log(test_pred.target_price / test_pred[model_col])
    q = r.groupby(test_pred.category).quantile([0.1, 0.9]).unstack()
    q.columns = ["lo", "hi"]
    return np.exp(q)


def rs(x: float) -> str:
    return f"Rs {x:,.0f}" if abs(x) >= 100 else f"Rs {x:,.2f}"


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------

meta, _ = load_model()
items, history, features, metrics, by_cat, test_pred = load_data()
pred = predict_next_week(meta, features)
pred = pred.merge(items[["item", "display_name", "default_qty", "in_default_basket"]], on="item")

model_col = f"pred_{meta['kind']}"
bands = error_bands(test_pred, model_col)
pred["low"] = pred.pred_price * pred.category.map(bands.lo)
pred["high"] = pred.pred_price * pred.category.map(bands.hi)

latest_period = int(pred.period.iloc[0])
this_week = period_to_label(latest_period)
next_week = period_to_label(latest_period + 1)
next_date = period_to_date(latest_period + 1)


# ----------------------------------------------------------------------------
# Sidebar: build the basket
# ----------------------------------------------------------------------------

with st.sidebar:
    st.header("🧺 Your weekly basket")
    household = st.slider("Household size (people)", 1, 10, 4,
                          help="Default quantities are for a household of 4 and are scaled to this size.")
    default_items = pred.loc[pred.in_default_basket, "display_name"].tolist()
    all_names = (pred.sort_values(["category", "display_name"]).display_name.tolist())
    chosen = st.multiselect("Items in your basket", all_names, default=default_items,
                            help="Start from the 25 essential items, or add any of the 99 items "
                                 "DCS reports for Colombo.")
    st.caption("Change quantities in the table on the right.")
    st.divider()
    st.caption(f"Latest DCS report: **{this_week}**  \nPredicting: **{next_week}** "
               f"(week of {next_date:%d %b %Y})")


# ----------------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------------

st.title("🛒 FoodPrice LK")
st.markdown(f"Predicted retail prices of essential foods in **Colombo** for **next week "
            f"({next_week}, week of {next_date:%d %B %Y})**, and what your household's "
            f"weekly food basket is likely to cost.")

tab_basket, tab_trends, tab_movers, tab_model = st.tabs(
    ["🧺 Basket cost", "📈 Price trends", "🔥 Biggest movers", "ℹ️ About the model"])


# ----------------------------------------------------------------------------
# Tab 1: basket cost
# ----------------------------------------------------------------------------

with tab_basket:
    if not chosen:
        st.info("Add some items to your basket in the sidebar.")
    else:
        b = pred[pred.display_name.isin(chosen)].copy()
        scale = household / 4
        # Items added by the user (not in the default basket) start at 1 unit.
        b["qty"] = np.where(b.default_qty > 0, b.default_qty * scale, 1.0).round(2)
        b = b.sort_values(["category", "display_name"])

        edit = st.data_editor(
            b[["display_name", "category", "unit", "qty", "price", "pred_price", "pred_change_pct"]],
            column_config={
                "display_name": st.column_config.TextColumn("Item", disabled=True),
                "category": st.column_config.TextColumn("Category", disabled=True),
                "unit": st.column_config.TextColumn("Unit", disabled=True),
                "qty": st.column_config.NumberColumn("Qty / week", min_value=0.0, step=0.25,
                                                     format="%.2f",
                                                     help="Number of units you buy per week"),
                "price": st.column_config.NumberColumn(f"Price now ({this_week})", format="Rs %.2f",
                                                       disabled=True),
                "pred_price": st.column_config.NumberColumn(f"Predicted ({next_week})",
                                                            format="Rs %.2f", disabled=True),
                "pred_change_pct": st.column_config.NumberColumn("Change", format="%+.1f%%",
                                                                 disabled=True),
            },
            hide_index=True, width="stretch", key=f"editor_{household}_{len(chosen)}",
        )
        b["qty"] = edit["qty"].values
        now_total = float((b.qty * b.price).sum())
        next_total = float((b.qty * b.pred_price).sum())
        low_total = float((b.qty * b.low).sum())
        high_total = float((b.qty * b.high).sum())

        c1, c2, c3 = st.columns(3)
        c1.metric(f"Basket cost now ({this_week})", rs(now_total))
        c2.metric(f"Predicted next week ({next_week})", rs(next_total),
                  delta=f"{next_total - now_total:+,.0f} Rs "
                        f"({(next_total / now_total - 1) * 100:+.1f}%)" if now_total else None,
                  delta_color="inverse")
        c3.metric("Likely range next week", f"{rs(low_total)} – {rs(high_total)}",
                  help="Based on the model's typical errors on 2026 test weeks "
                       "(10th–90th percentile, by category). Real prices fell inside "
                       "each item's range about 80% of the time.")

        st.metric("Estimated monthly food cost (× 4.33 weeks)", rs(next_total * 4.33))

        cat_cost = (b.assign(cost=b.qty * b.pred_price).groupby("category").cost.sum()
                    .sort_values(ascending=False))
        if cat_cost.sum() > 0:
            st.subheader("Where the money goes next week")
            st.bar_chart(cat_cost, horizontal=True, x_label="Rs per week", y_label="")


# ----------------------------------------------------------------------------
# Tab 2: price trends
# ----------------------------------------------------------------------------

with tab_trends:
    names = pred.sort_values("display_name").display_name.tolist()
    default_trend = chosen[0] if chosen else names[0]
    sel = st.selectbox("Item", names, index=names.index(default_trend))
    row = pred[pred.display_name == sel].iloc[0]
    years = st.slider("Show last N years", 1, 7, 3)

    h = history[history.item == row["item"]].sort_values("date")
    h = h[h.date >= h.date.max() - pd.DateOffset(years=years)]
    chart = pd.DataFrame({"Actual price": h.set_index("date").price})
    nxt = pd.DataFrame({"Predicted next week": [row.price, row.pred_price]},
                       index=[h.date.max(), next_date])
    chart = chart.join(nxt, how="outer")
    st.line_chart(chart, y_label=f"Rs per {row.unit}", color=["#2b2d42", "#d1495b"])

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
# Tab 3: biggest predicted movers
# ----------------------------------------------------------------------------

with tab_movers:
    st.markdown(f"Predicted change from **{this_week}** to **{next_week}** for all "
                f"{len(pred)} items.")
    cats = ["All"] + sorted(pred.category.unique())
    cat = st.selectbox("Category", cats)
    m = pred if cat == "All" else pred[pred.category == cat]
    m = m.sort_values("pred_change_pct")
    show = m[["display_name", "category", "unit", "price", "pred_price", "pred_change_pct"]]
    cfg = {
        "display_name": "Item", "category": "Category", "unit": "Unit",
        "price": st.column_config.NumberColumn("Now", format="Rs %.2f"),
        "pred_price": st.column_config.NumberColumn("Predicted", format="Rs %.2f"),
        "pred_change_pct": st.column_config.NumberColumn("Change", format="%+.1f%%"),
    }
    c1, c2 = st.columns(2)
    c1.subheader("📈 Expected to rise")
    c1.dataframe(show.iloc[::-1].head(10), column_config=cfg, hide_index=True,
                 width="stretch")
    c2.subheader("📉 Expected to fall")
    c2.dataframe(show.head(10), column_config=cfg, hide_index=True, width="stretch")
    with st.expander("All items"):
        st.dataframe(show.iloc[::-1], column_config=cfg, hide_index=True,
                     width="stretch")


# ----------------------------------------------------------------------------
# Tab 4: about
# ----------------------------------------------------------------------------

with tab_model:
    t = metrics["test"]
    chosen_name = metrics["chosen_model"]
    st.markdown(f"""
**Data.** Weekly average retail prices from the Department of Census and Statistics
(DCS) reports for main markets in the Colombo District, Jan 2020 – {this_week}
({history.period.nunique()} weeks, {history["item"].nunique()} items). Prices were extracted from the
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
        "Up/down correct": (f"{t[k]['direction_acc_pct']:.0f}%" if t[k]["direction_acc_pct"]
                            is not None else "–"),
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
