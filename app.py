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
:root { --ink:#2B2D42; --muted:#6B6E80; --brand:#0E8F9C; --brand-dark:#0B5F68;
        --leaf:#E63946; --mint:#9ED9DF; --sand:#FFF1DC; --line:#F0E2CC; --saffron:#F4A300; }
.block-container { padding-top: 4.6rem; max-width: 1280px; }
[data-testid="stHeader"] { background: rgba(255,248,238,.85); backdrop-filter: blur(6px); }

/* ---------- hero banner ---------- */
.hero {
    position: relative; overflow: hidden; border-radius: 1.4rem; color: #fff;
    padding: 1.9rem 2.2rem 1.7rem 2.2rem; margin-bottom: 1.1rem;
    background: radial-gradient(circle at 88% 15%, rgba(244,163,0,.55) 0, transparent 38%),
                radial-gradient(circle at 10% 110%, rgba(15,163,177,.28) 0, transparent 42%),
                linear-gradient(115deg, #B5172B 0%, #E63946 45%, #F77F00 100%);
    box-shadow: 0 12px 30px -12px rgba(181,23,43,.55);
}
.hero::after { content:"🥥 🌶️ 🍚 🐟 🥕 🍌"; position:absolute; right:1.8rem; top:1.5rem;
               font-size:1.7rem; letter-spacing:.3rem; opacity:.28; }
@media (max-width: 1100px) { .hero::after { display:none; } }
.hero h1 { color:#fff; font-size:2.35rem; font-weight:700; margin:0; padding:0; line-height:1.15; }
.hero p  { color:rgba(255,255,255,.88); font-size:1.02rem; margin:.35rem 0 .9rem 0; }
.chip { display:inline-block; background:rgba(255,255,255,.16); border:1px solid rgba(255,255,255,.28);
        backdrop-filter: blur(4px); border-radius:999px; padding:.22rem .8rem; margin:0 .4rem .3rem 0;
        font-size:.83rem; font-weight:500; }

/* ---------- sticky summary tiles ---------- */
.st-key-summary { position: sticky; top: 3.75rem; z-index: 50; background: #FFF8EE;
                  padding: .35rem 0 .55rem 0; }
.tiles { display:grid; grid-template-columns: repeat(4, 1fr); gap:.8rem; }
.tile { background:#fff; border:1px solid var(--line); border-radius:1rem; padding:.8rem 1rem;
        box-shadow:0 2px 10px -6px rgba(43,45,66,.25); }
.tile .lbl { color:var(--muted); font-size:.8rem; font-weight:500; }
.tile .val { color:var(--ink); font-size:1.45rem; font-weight:700; line-height:1.3; }
.tile .sub { font-size:.8rem; color:var(--muted); }
.tile.accent { background:linear-gradient(135deg,#E63946,#F77F00); border:none; }
.tile.accent .lbl, .tile.accent .sub { color:rgba(255,255,255,.85); }
.tile.accent .val { color:#fff; }
@media (max-width: 800px) { .tiles { grid-template-columns: repeat(2, 1fr); } }

/* ---------- tabs as pills ---------- */
.stTabs [role="tablist"] { gap:.4rem; flex-wrap:wrap; border:none; box-shadow:none; padding-bottom:.3rem; }
.stTabs [data-testid="stTab"] { background:#fff; border:1px solid var(--line); border-radius:999px;
    padding:.3rem .95rem; height:auto; transition: background .15s ease; }
.stTabs [data-testid="stTab"]:hover { background:var(--sand); }
.stTabs [data-testid="stTab"][data-selected="true"] { background:var(--leaf); border-color:var(--leaf); }
.stTabs [data-testid="stTab"][data-selected="true"] p { color:#fff !important; }
.stTabs .react-aria-SelectionIndicator { display:none !important; }

/* main tabs: larger, with a divider line and space below */
.stTabs [role="tablist"] { gap:.55rem; row-gap:.55rem; padding-bottom:1rem; margin-bottom:1.2rem;
                           border-bottom:1px solid var(--line) !important; }
.stTabs [data-testid="stTab"] { padding:.5rem 1.15rem; }
.stTabs [data-testid="stTab"] p { font-weight:500; }

/* food-group tabs (tabs inside a tab): smaller, on a soft panel, teal when selected */
.stTabs .stTabs [role="tablist"] { background:var(--sand); border:1px solid var(--line) !important;
    border-radius:1rem; padding:.7rem .8rem; margin:.2rem 0 1.4rem 0; gap:.45rem; row-gap:.5rem; }
.stTabs .stTabs [data-testid="stTab"] { padding:.28rem .85rem; }
.stTabs .stTabs [data-testid="stTab"] p { font-size:.9rem; }
.stTabs .stTabs [data-testid="stTab"][data-selected="true"] { background:var(--brand); border-color:var(--brand); }
.group-count { color:var(--muted); font-size:.88rem; margin:-.6rem 0 .8rem .2rem; }
.group-label { color:var(--muted); font-size:.82rem; font-weight:600; letter-spacing:.04em;
               text-transform:uppercase; margin:0 0 .45rem .2rem; }

/* ---------- item cards ---------- */
[class*="st-key-card_"] { background:#fff; border-radius:1.1rem !important;
    transition: transform .18s ease, box-shadow .18s ease, border-color .18s ease; }
[class*="st-key-card_"]:hover { transform: translateY(-4px);
    box-shadow: 0 14px 28px -14px rgba(43,45,66,.35); }
[class*="st-key-card_in_"] { border-color: var(--brand) !important;
    box-shadow: 0 0 0 1px var(--brand), 0 8px 20px -14px rgba(14,143,156,.55); }
[class*="st-key-card_"] img { border-radius:.8rem; aspect-ratio:1/1; object-fit:cover; }
.item-icon  { font-size:3.6rem; line-height:1; text-align:center; padding:1.2rem 0;
              background:var(--sand); border-radius:.8rem; }
.item-name  { font-weight:600; font-size:1rem; min-height:2.5em; line-height:1.25; margin-top:.15rem; }
.item-unit  { color:var(--muted); font-size:.8rem; margin-bottom:.45rem; }
.prices { display:flex; justify-content:space-between; align-items:flex-end;
          background:var(--sand); border-radius:.7rem; padding:.45rem .6rem; }
.prices .k { color:var(--muted); font-size:.72rem; }
.prices .v { font-weight:700; font-size:1rem; }
.pill { display:inline-block; border-radius:999px; padding:.05rem .5rem; font-size:.75rem; font-weight:600; }
.up   { color:#C1121F; } .pill.up   { background:#FDE4E6; }
.down { color:#0B7C87; } .pill.down { background:#DDF3F5; }
.flat { color:#6c757d; } .pill.flat { background:#eceff1; }
.item-unit .badge { float:right; }
.badge { background:#fff3d6; color:#9a6400; border-radius:999px; padding:.05rem .5rem;
         font-size:.68rem; font-weight:600; }

/* ---------- guided steps ---------- */
.steps { display:grid; grid-template-columns: repeat(3, 1fr); gap:.8rem; margin:0 0 1rem 0; }
.step { display:flex; gap:.75rem; align-items:center; background:#fff; border:1px solid var(--line);
        border-radius:1rem; padding:.7rem .9rem; }
.num { flex:0 0 2.1rem; height:2.1rem; border-radius:50%; background:var(--brand); color:#fff;
       display:flex; align-items:center; justify-content:center; font-weight:700; }
.step b { display:block; font-size:.95rem; }
.step span { color:var(--muted); font-size:.8rem; line-height:1.3; display:block; }
.step-title { display:flex; align-items:center; gap:.6rem; font-size:1.25rem; font-weight:700;
              margin:1.6rem 0 .1rem 0; }
.st-key-step1 .step-title { margin-top:.2rem; }
.step-title .num { flex-basis:1.9rem; height:1.9rem; font-size:.95rem; }
.step-hint { color:var(--muted); font-size:.88rem; margin:.15rem 0 1.3rem 0; }
.st-key-step1 { background:#fff; border:1px solid var(--line); border-radius:1.1rem;
                padding:1rem 1.3rem .6rem 1.3rem; margin-bottom:.8rem; }
.next-hint { background:#E3F6F8; border:1px dashed #9ED9DF; color:#0B5F68; border-radius:.9rem;
             padding:.75rem 1rem; margin-top:1rem; font-size:.92rem; }
@media (max-width: 800px) { .steps { grid-template-columns: 1fr; } }

/* ---------- plain-language tabs ---------- */
.thumb { border-radius:.7rem; object-fit:cover; flex:0 0 auto; }
.thumb-icon { background:var(--sand); display:flex; align-items:center; justify-content:center; font-size:1.6rem; }
.story { display:flex; gap:1.1rem; align-items:flex-start; background:#fff; border:1px solid var(--line);
         border-radius:1.1rem; padding:1rem 1.2rem; margin:.4rem 0 1rem 0; }
.story-title { font-size:1.2rem; font-weight:700; }
.story p { margin:.3rem 0 .5rem 0; line-height:1.6; }
.tip { background:#fff8e6; border-radius:.7rem; padding:.45rem .8rem; font-size:.9rem; color:#7a5300; }
.alert-head { font-weight:700; font-size:1.1rem; padding:.55rem .9rem; border-radius:.8rem; margin-bottom:.5rem; }
.alert-head span { font-weight:500; font-size:.8rem; margin-left:.5rem; opacity:.8; }
.up-head { background:#FDE4E6; color:#C1121F; } .down-head { background:#DDF3F5; color:#0B5F68; }
.alert-row { display:flex; gap:.8rem; align-items:center; background:#fff; border:1px solid var(--line);
             border-radius:.9rem; padding:.5rem .7rem; margin-bottom:.45rem; }
.alert-main { flex:1; line-height:1.35; }
.alert-chg { text-align:right; line-height:1.5; }
.badge.mine { background:#DDF3F5; color:#0B5F68; margin-left:.4rem; }
.explain { display:grid; grid-template-columns:repeat(3,1fr); gap:.9rem; margin:.3rem 0 1rem 0; }
.ex-card { background:#fff; border:1px solid var(--line); border-radius:1.1rem; padding:1rem 1.1rem; }
.ex-card p { color:#4a4e5a; font-size:.9rem; line-height:1.55; margin:.35rem 0 0 0; }
.ex-icon { font-size:1.8rem; margin-bottom:.2rem; }
@media (max-width: 800px) { .explain { grid-template-columns:1fr; } .story { flex-direction:column; } }

/* ---------- metrics elsewhere, sidebar, footer ---------- */
[data-testid="stMetric"] { background:#fff; border:1px solid var(--line); border-radius:1rem;
                           padding:.7rem 1rem; }
[data-testid="stSidebar"] { background: linear-gradient(180deg,#FFE3B3 0%,#FFF8EE 100%); }
.footer { text-align:center; color:var(--muted); font-size:.8rem; margin-top:2.5rem;
          padding-top:1rem; border-top:1px solid var(--line); }
</style>
""", unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# Loading and prediction (cached)
# ----------------------------------------------------------------------------

def files_version(*paths: Path) -> tuple:
    """Size and modification time of each file. Passed to the cached loaders so a
    new DCS report or retrained model (pushed to the repo) clears the cache."""
    return tuple((p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in paths if p.exists())


def data_version() -> tuple:
    return files_version(DATA / "basket.json", DATA / "clean_weekly_prices.csv", DATA / "features.csv",
                         REPORTS / "metrics.json", REPORTS / "test_predictions.csv")


def model_version() -> tuple:
    return files_version(*sorted(MODELS.glob("*")))


@st.cache_resource
def load_model(version: tuple = ()):
    meta = json.loads((MODELS / "model_meta.json").read_text(encoding="utf-8"))
    boosters = {}
    if "lightgbm" in meta["files"]:
        boosters["lightgbm"] = lgb.Booster(model_file=str(MODELS / meta["files"]["lightgbm"]))
    if "catboost" in meta["files"]:
        from catboost import CatBoostRegressor
        boosters["catboost"] = CatBoostRegressor().load_model(str(MODELS / meta["files"]["catboost"]))
    return meta, boosters


@st.cache_data
def load_data(version: tuple = ()):
    items = pd.DataFrame(json.loads((DATA / "basket.json").read_text(encoding="utf-8")))
    history = pd.read_csv(DATA / "clean_weekly_prices.csv", parse_dates=["date"])
    features = pd.read_csv(DATA / "features.csv")
    metrics = json.loads((REPORTS / "metrics.json").read_text(encoding="utf-8"))
    test_pred = pd.read_csv(REPORTS / "test_predictions.csv")
    return items, history, features, metrics, test_pred


@st.cache_data
def predict_next_week(_meta, features: pd.DataFrame) -> pd.DataFrame:
    """Predict the period after the latest report for every item."""
    _, boosters = load_model(model_version())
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
        return f"<span class='pill up'>▲ {pct:.1f}%</span>"
    if pct < -0.05:
        return f"<span class='pill down'>▼ {abs(pct):.1f}%</span>"
    return "<span class='pill flat'>● 0.0%</span>"


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------

meta, _ = load_model(model_version())
items, history, features, metrics, test_pred = load_data(data_version())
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
    st.header("🧭 How to use")
    st.markdown("1. **Household:** set how many people you buy food for.\n"
                "2. **Choose items:** adjust weekly quantities on the item cards.\n"
                "3. **My basket:** see your list and next week's total cost.")
    st.divider()
    st.caption(f"Latest DCS report: **{this_week}**  \nPredicting: **{next_week}** "
               f"(week of {next_date:%d %b %Y})")
    st.caption("Prices: open-market averages, main markets in Colombo District "
               "(Department of Census and Statistics).")


# ----------------------------------------------------------------------------
# Header + summary bar
# ----------------------------------------------------------------------------

st.markdown(f"""
<div class="hero">
  <h1>🛒 FoodPrice LK</h1>
  <p>Next week's essential food prices in Colombo, and what your household basket will cost.</p>
  <span class="chip">📍 Colombo District</span>
  <span class="chip">📅 Latest report {this_week}</span>
  <span class="chip">🔮 Predicting week of {next_date:%d %b %Y}</span>
  <span class="chip">🥗 {len(pred)} items</span>
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div class="steps">
  <div class="step"><div class="num">1</div><div><b>Tell us your household</b>
    <span>How many people you buy food for</span></div></div>
  <div class="step"><div class="num">2</div><div><b>Choose items &amp; amounts</b>
    <span>Typical quantities are pre-filled; change any of them</span></div></div>
  <div class="step"><div class="num">3</div><div><b>See next week's cost</b>
    <span>Your basket total, now vs predicted next week</span></div></div>
</div>
""", unsafe_allow_html=True)

with st.container(key="step1"):
    st.markdown("<div class='step-title'>🏠 How many people live in your home?</div>",
                unsafe_allow_html=True)
    c1, c2 = st.columns([3, 2], gap="large")
    with c1:
        st.slider("Household size (people)", 1, 10, key="household", on_change=on_household_change,
                  format="%d people", label_visibility="collapsed")
        st.caption("We suggest typical weekly amounts for this many people. "
                   "Changing it rescales every quantity in your basket.")
    with c2:
        st.button("⭐ Start with a typical basket", width="stretch", type="primary",
                  on_click=lambda: default_quantities(st.session_state.household),
                  help="25 essential items (rice, dhal, coconut, vegetables, fish, ...) "
                       "with typical weekly amounts for your household.")
        st.button("✕ Start with an empty basket", width="stretch", on_click=clear_basket,
                  help="Set every quantity to 0 and pick items yourself.")

with st.container(key="summary"):
    if now_total:
        diff = next_total - now_total
        trend = change_html(diff / now_total * 100)
        sub_next = f"{trend} &nbsp;{'+' if diff >= 0 else '−'}{rs(abs(diff))} vs now"
        rng = f"{rs(low_total)} – {rs(high_total)}"
    else:
        sub_next, rng = "add items to see a forecast", "–"
    st.markdown(f"""
<div class="tiles">
  <div class="tile"><div class="lbl">🧺 Items in basket</div><div class="val">{len(basket)}</div>
    <div class="sub">for {st.session_state.household} people</div></div>
  <div class="tile"><div class="lbl">💵 Cost now</div><div class="val">{rs(now_total)}</div>
    <div class="sub">at {this_week} prices</div></div>
  <div class="tile accent"><div class="lbl">🔮 Predicted next week</div><div class="val">{rs(next_total)}</div>
    <div class="sub">{sub_next}</div></div>
  <div class="tile" title="From the model's typical errors on unseen 2026 weeks (10th–90th percentile by
category): real prices fell inside each item's range about 80% of the time.">
    <div class="lbl">📏 Could be between ⓘ</div><div class="val" style="font-size:1.15rem">{rng}</div>
    <div class="sub">depending on the market</div></div>
</div>
""", unsafe_allow_html=True)

st.markdown("<div class='step-title'>🛍️ Choose your items and weekly amounts</div>"
            "<div class='step-hint'>Pick a food group, then use <b>+ / −</b> on each card. "
            "Set 0 to remove an item. Items in your basket have a <b style='color:#0B7C87'>teal border</b>."
            "</div>", unsafe_allow_html=True)

tab_build, tab_basket, tab_trends, tab_movers, tab_model = st.tabs(
    # Labels must stay the same on every rerun: Streamlit ties the selected tab to the
    # labels, so a changing count in a label would jump back to the first tab.
    ["🛍️ Choose items", "🧾 My basket & total", "🔍 Check a price",
     "🔔 Price alerts", "ℹ️ How it works"])


# ----------------------------------------------------------------------------
# Tab: choose items (category tabs with item cards)
# ----------------------------------------------------------------------------

def item_card(r):
    price_lbl, qty_lbl, step = UNITS.get(r.unit, (r.unit, "units / week", 1.0))
    state = "in" if st.session_state.get(r.key, 0) > 0 else "out"
    with st.container(border=True, key=f"card_{state}_{r.key}"):
        photo = find_photo(r.display_name)
        if photo:
            st.image(str(photo), width="stretch")
        else:
            st.markdown(f"<div class='item-icon'>{r.icon}</div>", unsafe_allow_html=True)
        badge = "<span class='badge'>★ essential</span>" if r.in_default_basket else ""
        st.markdown(
            f"<div class='item-name'>{r.display_name}</div>"
            f"<div class='item-unit'>{price_lbl}{badge}</div>"
            f"<div class='prices'>"
            f"<div><div class='k'>Now</div><div class='v'>{rs(r.price)}</div></div>"
            f"<div style='text-align:right'><div class='k'>Next week</div>"
            f"<div class='v'>{rs(r.pred_price)}</div></div></div>"
            f"<div style='text-align:right;margin-top:.3rem'>{change_html(r.pred_change_pct)}</div>",
            unsafe_allow_html=True)
        st.number_input(qty_lbl, min_value=0.0, max_value=100.0, step=step, format="%g", key=r.key)


with tab_build:
    st.markdown("<div class='group-label'>Pick a food group</div>", unsafe_allow_html=True)
    cats = [c for c in CATEGORY_ORDER if c in set(pred.category)]
    counts = basket.category.value_counts()
    cat_tabs = st.tabs([f"{CATEGORY_ICONS.get(c, '')} {c}" for c in cats])   # fixed labels (see above)
    for cat, tab in zip(cats, cat_tabs):
        with tab:
            rows = pred[pred.category == cat]
            n_in = int(counts.get(cat, 0))
            st.markdown(f"<div class='group-count'>{n_in} of {len(rows)} {cat.lower()} items in your basket</div>",
                        unsafe_allow_html=True)
            for start in range(0, len(rows), CARDS_PER_ROW):
                cols = st.columns(CARDS_PER_ROW)
                for col, r in zip(cols, rows.iloc[start:start + CARDS_PER_ROW].itertuples()):
                    with col:
                        item_card(r)
    if basket.empty:
        st.markdown("<div class='next-hint'>👆 Your basket is empty. Add amounts on the cards, or press "
                    "<b>⭐ Start with a typical basket</b> above.</div>", unsafe_allow_html=True)
    else:
        st.markdown(f"<div class='next-hint'>✅ <b>{len(basket)} items</b> chosen. Next week they will cost "
                    f"about <b>{rs(next_total)}</b>. Open the <b>🧾 My basket &amp; total</b> tab above "
                    f"to see the full list, monthly estimate and download.</div>", unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# Tab: my basket
# ----------------------------------------------------------------------------

with tab_basket:
    if basket.empty:
        st.info("Your basket is empty. Add items in **🛍️ Choose items**, or press "
                "**⭐ Start with a typical basket** at the top.")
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
                         color="#F28C00")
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
# Plain-language helpers
# ----------------------------------------------------------------------------

@st.cache_data
def photo_uri(path: str) -> str:
    import base64
    return "data:image/jpeg;base64," + base64.b64encode(Path(path).read_bytes()).decode()


def thumb_html(r, size: str = "3rem") -> str:
    photo = find_photo(r.display_name)
    if photo:
        return f"<img src='{photo_uri(str(photo))}' style='width:{size};height:{size}' class='thumb'>"
    return f"<div class='thumb thumb-icon' style='width:{size};height:{size}'>{r.icon}</div>"


def unit_word(unit: str) -> str:
    return UNITS.get(unit, (unit,))[0]


def outlook(pct: float) -> tuple[str, str]:
    """Plain-words verdict and a buying tip for a predicted % change."""
    if pct >= 5:
        return "noticeably <b class='up'>more expensive</b>", "💡 If you need it, buying this week could save you money."
    if pct >= 1:
        return "a little <b class='up'>more expensive</b>", "💡 Prices are creeping up; buying this week may save a little."
    if pct <= -5:
        return "noticeably <b class='down'>cheaper</b>", "💡 If you can wait, it should be cheaper next week."
    if pct <= -1:
        return "a little <b class='down'>cheaper</b>", "💡 If you can wait a week, you may save a little."
    return "<b>about the same</b>", "💡 No need to rush; the price should stay steady."


# ----------------------------------------------------------------------------
# Tab: check a price
# ----------------------------------------------------------------------------

with tab_trends:
    options = pred.sort_values("display_name")
    labels = (options.icon + " " + options.display_name).tolist()
    first = basket.iloc[0] if not basket.empty else pred.iloc[0]
    c1, c2 = st.columns([2, 3])
    sel = c1.selectbox("Which food do you want to check?", labels,
                       index=labels.index(f"{first.icon} {first.display_name}"))
    periods = {"6 months": 0.5, "1 year": 1, "3 years": 3, "All (since 2020)": 7}
    period = c2.radio("Show prices for the last", list(periods), index=1, horizontal=True)
    row = options.iloc[labels.index(sel)]

    h = history[history.item == row["item"]].sort_values("date")
    h = h[h.date >= h.date.max() - pd.DateOffset(months=int(periods[period] * 12))]
    diff = row.pred_price - row.price
    verdict, tip = outlook(row.pred_change_pct)
    yr = history[(history.item == row["item"]) &
                 (history.date <= history.date.max() - pd.DateOffset(years=1))].sort_values("date").tail(1)
    year_txt = ""
    if len(yr) and yr.price.notna().all():
        old = float(yr.price.iloc[0])
        ch = (row.price / old - 1) * 100
        year_txt = (f" A year ago it was <b>{rs(old)}</b>, so it is now "
                    + (f"<b class='up'>{ch:.0f}% more expensive</b>." if ch >= 1 else
                       f"<b class='down'>{-ch:.0f}% cheaper</b>." if ch <= -1 else "about the same price."))
    st.markdown(f"""
<div class="story">
  {thumb_html(row, "5.5rem")}
  <div>
    <div class="story-title">{row.display_name} <span class="item-unit">({unit_word(row.unit)})</span></div>
    <p>This week it costs <b>{rs(row.price)}</b>. Next week (from {next_date:%d %b}) we expect it to be
    {verdict}: about <b>{rs(row.pred_price)}</b> {change_html(row.pred_change_pct)}
    ({'+' if diff >= 0 else '−'}{rs(abs(diff))}). It will most likely be between
    <b>{rs(row.low)}</b> and <b>{rs(row.high)}</b>.{year_txt}</p>
    <div class="tip">{tip}</div>
  </div>
</div>
""", unsafe_allow_html=True)

    chart = pd.DataFrame({"Market price": h.set_index("date").price})
    nxt = pd.DataFrame({"Our forecast": [row.price, row.pred_price]}, index=[h.date.max(), next_date])
    st.line_chart(chart.join(nxt, how="outer"), y_label=f"Rs {unit_word(row.unit)}", x_label="",
                  color=["#2B2D42", "#E63946"], height=330)
    st.caption("The dark line is the average weekly price in Colombo markets. "
               "The short red line at the end is our forecast for next week.")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("This week", rs(row.price))
    c2.metric("Next week (forecast)", rs(row.pred_price))
    if h.price.notna().any():
        lo_i, hi_i = h.price.idxmin(), h.price.idxmax()
        c3.metric(f"Lowest in {period.split(' (')[0].lower()}", rs(h.price[lo_i]),
                  help=f"Week of {h.date[lo_i]:%d %b %Y}")
        c4.metric(f"Highest in {period.split(' (')[0].lower()}", rs(h.price[hi_i]),
                  help=f"Week of {h.date[hi_i]:%d %b %Y}")


# ----------------------------------------------------------------------------
# Tab: price alerts (biggest predicted changes)
# ----------------------------------------------------------------------------

def alert_rows(df: pd.DataFrame) -> str:
    out = []
    for r in df.itertuples():
        d = r.pred_price - r.price
        mine = "<span class='badge mine'>in your basket</span>" if r.qty > 0 else ""
        out.append(f"""
<div class="alert-row">{thumb_html(r)}
  <div class="alert-main"><b>{r.display_name}</b>{mine}<br>
    <span class="item-unit">{unit_word(r.unit)} · {rs(r.price)} → <b>{rs(r.pred_price)}</b></span></div>
  <div class="alert-chg">{change_html(r.pred_change_pct)}<br>
    <span class="item-unit">{'+' if d >= 0 else '−'}{rs(abs(d))}</span></div>
</div>""")
    return "".join(out)


with tab_movers:
    st.markdown(f"Foods whose price is expected to **change the most next week** (from {next_date:%d %b}). "
                f"Use it to decide what to buy now and what can wait.")
    cat = st.selectbox("Food group", ["All foods"] + CATEGORY_ORDER)
    only_mine = st.toggle("Only items in my basket", value=False, disabled=basket.empty)
    m = pred if cat == "All foods" else pred[pred.category == cat]
    if only_mine:
        m = m[m.qty > 0]
    rising = m[m.pred_change_pct >= 0.5].sort_values("pred_change_pct", ascending=False).head(8)
    falling = m[m.pred_change_pct <= -0.5].sort_values("pred_change_pct").head(8)
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown("<div class='alert-head up-head'>⬆️ Getting more expensive<span>buy early if you can</span>"
                    "</div>", unsafe_allow_html=True)
        st.markdown(alert_rows(rising) if len(rising) else
                    "<div class='item-unit'>No big price rises expected here. 🎉</div>", unsafe_allow_html=True)
    with c2:
        st.markdown("<div class='alert-head down-head'>⬇️ Getting cheaper<span>worth waiting for</span>"
                    "</div>", unsafe_allow_html=True)
        st.markdown(alert_rows(falling) if len(falling) else
                    "<div class='item-unit'>No big price drops expected here.</div>", unsafe_allow_html=True)
    steady = len(m) - len(rising) - len(falling)
    if steady > 0:
        st.caption(f"The other {steady} foods are expected to stay about the same (or change less than shown).")


# ----------------------------------------------------------------------------
# Tab: how it works
# ----------------------------------------------------------------------------

with tab_model:
    t = metrics["test"]
    chosen_name = metrics["chosen_model"]
    bm = metrics["test_basket"]
    mape = t[chosen_name]["MAPE_pct"]
    st.markdown(f"""
<div class="explain">
  <div class="ex-card"><div class="ex-icon">📰</div><b>Where the prices come from</b>
    <p>Every week the Department of Census and Statistics (DCS) publishes average food prices
    from the main markets in Colombo. We use {history.period.nunique()} weeks of these prices,
    from January 2020 to today, covering {history["item"].nunique()} foods.</p></div>
  <div class="ex-card"><div class="ex-icon">🧠</div><b>How we predict next week</b>
    <p>A computer model studied 7 years of these prices. It looks at how each food's price moved
    in recent weeks, the time of year (like Avurudu in April and December festivals) and whether
    whole food groups are rising or falling, then estimates next week's price.</p></div>
  <div class="ex-card"><div class="ex-icon">🎯</div><b>How accurate is it?</b>
    <p>We tested it on 2026 weeks it had never seen. Predictions were typically within
    <b>{mape:.0f}%</b> of the real price (about Rs {mape * 5:.0f} on a Rs 500 item), and a family's
    weekly basket total was within about <b>{bm['basket_MAPE_pct']:.0f}%</b>.</p></div>
</div>
""", unsafe_allow_html=True)

    st.markdown("""
#### Good to know
- 📍 These are **Colombo market averages**. Your local shop or supermarket may charge more or less.
- ⛈️ The model learns from past prices, so it **cannot foresee sudden events** such as floods,
  import bans or a fuel price rise.
- 🧺 The "typical basket" amounts are **examples** to get you started, not official figures.
- 🎓 This is a **student project**, not an official DCS service.
""")

    with st.expander("📊 Technical details (model, accuracy tables, charts)"):
        st.markdown(f"""
**Data.** DCS "Open Market Weekly Average Retail Prices", Colombo District, Jan 2020 – {this_week}
({history.period.nunique()} weeks, {history["item"].nunique()} items), extracted from the published PDF reports.

**Model.** A single **{chosen_name.title()}** gradient-boosting model for all items predicts next week's
*relative* price change (log ratio) from lagged prices (1–48 weeks), rolling means and volatility,
market-wide and category-wide momentum, the week's min–max range and calendar features. Hyperparameters
were tuned with Optuna using expanding-window time-series cross-validation (2023, 2024, 2025);
the model was chosen on 2025 and tested once on 2026.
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
        st.markdown(f"Default 25-item basket total, 2026: error **{bm['basket_MAPE_pct']:.2f}%** "
                    f"(naive: {bm['naive_basket_MAPE_pct']:.2f}%). MASE below 1 means better than naive.")
        c1, c2 = st.columns(2)
        if (REPORTS / "basket_total_test.png").exists():
            c1.image(str(REPORTS / "basket_total_test.png"), caption="Basket cost: actual vs predicted, 2026")
        if (REPORTS / "feature_importance.png").exists():
            c2.image(str(REPORTS / "feature_importance.png"), caption="What the model relies on")
        st.caption("Source: Department of Census and Statistics, Sri Lanka — statistics.gov.lk.")

st.markdown(f"<div class='footer'>🛒 FoodPrice LK · Data: Department of Census and Statistics, "
            f"Sri Lanka · Model trained through {meta['trained_through']} · "
            f"Predictions are estimates, not official figures.</div>", unsafe_allow_html=True)
