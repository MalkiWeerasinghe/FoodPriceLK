"""
Train and evaluate models that predict next week's retail price of each item.

Input : data/processed/features.csv   (from src/prepare_data.py)
        data/processed/basket.json    (default basket quantities)
Output: models/foodprice_model.joblib  deployed model (+ feature list, metadata)
        reports/metrics.json           overall / validation / test metrics
        reports/metrics_by_category.csv
        reports/test_predictions.csv
        reports/best_params.json
        reports/*.png                  feature importance, basket total plot

Approach
  * Target: y = log(next price / current price), i.e. next week's relative
    change. Prices range from ~Rs 20 to ~Rs 7,000 and roughly doubled after
    2022; trees cannot predict above the range they were trained on, so
    predicting relative change (and using ratio features) keeps the model
    valid at new price levels. Prediction: price_next = price * exp(y_hat).
  * One global model for all items; item and category are categorical inputs.
  * Time-based split by the week being predicted:
        train <= 2024 | validation 2025 | test 2026 (held out until the end)
  * Hyperparameters tuned with Optuna on expanding-window time-series CV
    (validate on 2023, 2024, 2025, each time training on all earlier data).
  * Baselines: naive (next = this week), 4-week moving average, Ridge.
    Candidates: LightGBM, CatBoost, and their average (voting ensemble).
    The deployed model is chosen on 2025 validation, then evaluated once on
    2026 and finally refit on all data.

Usage:
    python src/train.py                    # default: 25 LightGBM + 10 CatBoost trials (~25 min)
    python src/train.py --trials-lgbm 10 --trials-cat 4   # quick run
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import joblib
import lightgbm as lgb
import matplotlib
import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)
optuna.logging.set_verbosity(optuna.logging.WARNING)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
SEED = 42

TRAIN_END, VALID_YEAR, TEST_YEAR = 2024, 2025, 2026
CV_YEARS = [2023, 2024, 2025]          # expanding-window validation folds

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model_utils import CAT_FEATURES, FEATURES, NUM_FEATURES, add_model_features  # noqa: E402


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------

def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA / "features.csv", parse_dates=["date"])
    df = df[df.price.notna() & df.lag_12.notna()]               # need 12 weeks of history
    df = add_model_features(df)                                  # scale-free inputs
    df["target_year"] = 2000 + df.target_period // 48
    df["y"] = np.log(df.target_price / df.price)
    return df.replace([np.inf, -np.inf], np.nan)


def labelled(df: pd.DataFrame) -> pd.DataFrame:
    return df[df.y.notna()]


# ----------------------------------------------------------------------------
# Metrics (on prices, after converting predicted log-change back to Rs)
# ----------------------------------------------------------------------------

def price_metrics(price, actual, pred_y) -> dict:
    pred = price * np.exp(pred_y)
    err = pred - actual
    naive_mae = np.mean(np.abs(price - actual))
    direction = np.sign(pred - price) == np.sign(actual - price)
    moved = actual != price
    return {
        "MAE_Rs": float(np.mean(np.abs(err))),
        "RMSE_Rs": float(np.sqrt(np.mean(err ** 2))),
        "MAPE_pct": float(np.mean(np.abs(err) / actual) * 100),
        "MASE": float(np.mean(np.abs(err)) / naive_mae),      # < 1 = beats naive
        # Share of weeks where the predicted up/down move was right. Not
        # defined for a model that always predicts "no change" (naive).
        "direction_acc_pct": (float(direction[moved].mean() * 100)
                              if np.any(pred_y != 0) else None),
        "n": int(len(actual)),
    }


def mae_log(y, pred) -> float:
    return float(np.mean(np.abs(y - pred)))


# ----------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------

MAX_TREES, EARLY_STOP = 1500, 100


def fit_lgbm(params, tr, va=None, n_estimators=None):
    model = lgb.LGBMRegressor(
        n_estimators=n_estimators or MAX_TREES, random_state=SEED, verbose=-1, n_jobs=4, **params)
    if va is not None:
        model.fit(tr[FEATURES], tr.y, eval_X=(va[FEATURES],), eval_y=(va.y,), eval_metric="l1",
                  callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False)])
    else:
        model.fit(tr[FEATURES], tr.y)
    return model


def fit_cat(params, tr, va=None, n_estimators=None):
    # one_hot_max_size > number of items: one-hot encode item/category instead
    # of CatBoost's target statistics -- same accuracy here, ~10x faster.
    model = CatBoostRegressor(
        iterations=n_estimators or MAX_TREES, random_seed=SEED, verbose=False,
        cat_features=CAT_FEATURES, eval_metric="MAE", thread_count=-1,
        one_hot_max_size=128, border_count=64,
        allow_writing_files=False,          # no catboost_info/ log folders
        **params)
    if va is not None:
        model.fit(tr[FEATURES], tr.y, eval_set=(va[FEATURES], va.y),
                  early_stopping_rounds=EARLY_STOP, use_best_model=True)
    else:
        model.fit(tr[FEATURES], tr.y)
    return model


def best_iter(model) -> int:
    if isinstance(model, lgb.LGBMRegressor):
        return int(model.best_iteration_ or model.n_estimators)
    return int(model.get_best_iteration() + 1)


def fit_ridge(tr):
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_FEATURES),
        ("num", StandardScaler(), NUM_FEATURES),
    ])
    model = make_pipeline(pre, Ridge(alpha=1.0))
    model.fit(tr[FEATURES].fillna({c: 0 for c in NUM_FEATURES}), tr.y)
    return model


def predict(model, df):
    X = df[FEATURES]
    if not isinstance(model, (lgb.LGBMRegressor, CatBoostRegressor)):
        X = X.fillna({c: 0 for c in NUM_FEATURES})
    return model.predict(X)


# ----------------------------------------------------------------------------
# Hyperparameter tuning: expanding-window CV over CV_YEARS
# ----------------------------------------------------------------------------

def cv_folds(data):
    for year in CV_YEARS:
        yield data[data.target_year < year], data[data.target_year == year]


def tune(kind: str, data: pd.DataFrame, n_trials: int):
    fit = fit_lgbm if kind == "lgbm" else fit_cat

    def space(trial):
        if kind == "lgbm":
            return dict(
                objective=trial.suggest_categorical("objective", ["regression_l1", "huber", "regression"]),
                learning_rate=trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
                num_leaves=trial.suggest_int("num_leaves", 15, 255, log=True),
                min_child_samples=trial.suggest_int("min_child_samples", 20, 400, log=True),
                colsample_bytree=trial.suggest_float("colsample_bytree", 0.4, 1.0),
                subsample=trial.suggest_float("subsample", 0.5, 1.0),
                subsample_freq=1,
                reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 10, log=True),
                reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 10, log=True),
            )
        return dict(
            loss_function=trial.suggest_categorical("loss_function", ["MAE", "RMSE", "Huber:delta=0.05"]),
            learning_rate=trial.suggest_float("learning_rate", 0.03, 0.2, log=True),
            depth=trial.suggest_int("depth", 4, 8),
            l2_leaf_reg=trial.suggest_float("l2_leaf_reg", 1, 30, log=True),
            random_strength=trial.suggest_float("random_strength", 0.1, 5, log=True),
        )

    def objective(trial):
        params = space(trial)
        scores, iters = [], []
        for tr, va in cv_folds(data):
            m = fit(params, tr, va)
            scores.append(mae_log(va.y, predict(m, va)))
            iters.append(best_iter(m))
        trial.set_user_attr("n_estimators", int(np.mean(iters)))
        return float(np.mean(scores))

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    best = study.best_trial
    params = space(optuna.trial.FixedTrial(best.params))
    return params, best.user_attrs["n_estimators"], best.value


# ----------------------------------------------------------------------------
# Evaluation helpers
# ----------------------------------------------------------------------------

def evaluate_all(preds: dict[str, np.ndarray], df: pd.DataFrame) -> dict:
    return {name: price_metrics(df.price.values, df.target_price.values, p) for name, p in preds.items()}


def basket_totals(df: pd.DataFrame, pred_y: np.ndarray, qty: pd.Series) -> pd.DataFrame:
    d = df.assign(pred_price=df.price * np.exp(pred_y), qty=df.item.astype(str).map(qty))
    d = d[d.qty > 0]
    d["actual_cost"] = d.qty * d.target_price
    d["pred_cost"] = d.qty * d.pred_price
    d["naive_cost"] = d.qty * d.price
    return d.groupby("target_period")[["actual_cost", "pred_cost", "naive_cost"]].sum()


def basket_metrics(t: pd.DataFrame) -> dict:
    return {
        "basket_MAE_Rs": float((t.pred_cost - t.actual_cost).abs().mean()),
        "basket_MAPE_pct": float(((t.pred_cost - t.actual_cost).abs() / t.actual_cost).mean() * 100),
        "naive_basket_MAE_Rs": float((t.naive_cost - t.actual_cost).abs().mean()),
        "naive_basket_MAPE_pct": float(((t.naive_cost - t.actual_cost).abs() / t.actual_cost).mean() * 100),
        "weeks": int(len(t)),
    }


def export_for_app(kind, lgb_model, cat_model, df, data):
    """Save the deployed model in each library's own format (no pickle), so
    the app needs neither scikit-learn nor matching library versions."""
    files = {}
    if lgb_model is not None:
        lgb_model.booster_.save_model(str(MODELS / "lgbm_model.txt"))
        files["lightgbm"] = "lgbm_model.txt"
    if cat_model is not None:
        cat_model.save_model(str(MODELS / "catboost_model.cbm"))
        files["catboost"] = "catboost_model.cbm"
    meta = {
        "kind": kind,
        "files": files,
        "features": FEATURES,
        "categories": {c: [str(x) for x in df[c].cat.categories] for c in CAT_FEATURES},
        "target": "log(next_price / price)",
        "trained_through": str(data.date.max().date()),
    }
    (MODELS / "model_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def print_table(title: str, results: dict):
    print(f"\n{title}")
    print(f"  {'model':16s} {'MAE Rs':>9s} {'RMSE Rs':>9s} {'MAPE %':>8s} {'MASE':>6s} {'Dir %':>6s}")
    for name, m in results.items():
        print(f"  {name:16s} {m['MAE_Rs']:9.2f} {m['RMSE_Rs']:9.2f} {m['MAPE_pct']:8.2f} "
              f"{m['MASE']:6.3f} {'-' if m['direction_acc_pct'] is None else format(m['direction_acc_pct'], '6.1f'):>6s}")


# ----------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trials-lgbm", type=int, default=25)
    ap.add_argument("--trials-cat", type=int, default=10)
    args = ap.parse_args(argv)
    MODELS.mkdir(exist_ok=True)
    REPORTS.mkdir(exist_ok=True)
    t0 = time.time()

    df = load_data()
    data = labelled(df)
    basket = pd.DataFrame(json.loads((DATA / "basket.json").read_text(encoding="utf-8")))
    qty = basket.set_index("item").default_qty

    dev = data[data.target_year <= VALID_YEAR]                   # used for tuning
    train = data[data.target_year <= TRAIN_END]
    valid = data[data.target_year == VALID_YEAR]
    test = data[data.target_year == TEST_YEAR]
    print(f"Rows: train {len(train)} | valid {len(valid)} | test {len(test)} | items {df.item.nunique()}")

    # --- 1. Tune --------------------------------------------------------------
    print(f"Tuning LightGBM ({args.trials_lgbm} trials x {len(CV_YEARS)} folds)...")
    lgb_params, lgb_n, lgb_cv = tune("lgbm", dev, args.trials_lgbm)
    print(f"  best CV MAE(log) {lgb_cv:.5f}  n_estimators {lgb_n}  {lgb_params}")
    print(f"Tuning CatBoost ({args.trials_cat} trials x {len(CV_YEARS)} folds)...")
    cat_params, cat_n, cat_cv = tune("cat", dev, args.trials_cat)
    print(f"  best CV MAE(log) {cat_cv:.5f}  n_estimators {cat_n}  {cat_params}")

    # --- 2. Validation (train <= 2024, evaluate 2025) -> choose model --------
    def fit_set(tr):
        m_lgb = fit_lgbm(lgb_params, tr, n_estimators=lgb_n)
        m_cat = fit_cat(cat_params, tr, n_estimators=cat_n)
        m_ridge = fit_ridge(tr)
        return m_lgb, m_cat, m_ridge

    def all_preds(models, ev):
        m_lgb, m_cat, m_ridge = models
        p_lgb, p_cat = predict(m_lgb, ev), predict(m_cat, ev)
        return {
            "naive": np.zeros(len(ev)),
            "moving_avg_4": ev.roll_mean_4_r.fillna(0).values,
            "ridge": predict(m_ridge, ev),
            "lightgbm": p_lgb,
            "catboost": p_cat,
            "ensemble": (p_lgb + p_cat) / 2,
        }

    val_preds = all_preds(fit_set(train), valid)
    val_results = evaluate_all(val_preds, valid)
    print_table(f"Validation {VALID_YEAR} (trained on <= {TRAIN_END})", val_results)
    candidates = ["lightgbm", "catboost", "ensemble"]
    chosen = min(candidates, key=lambda k: val_results[k]["MAE_Rs"])
    print(f"  -> chosen on validation: {chosen}")

    # --- 3. Test (train <= 2025, evaluate 2026, once) -------------------------
    test_models = fit_set(dev)
    test_preds = all_preds(test_models, test)
    test_results = evaluate_all(test_preds, test)
    print_table(f"Test {TEST_YEAR} (trained on <= {VALID_YEAR})", test_results)

    by_cat = []
    for cat, g in test.groupby("category", observed=True):
        idx = test.index.get_indexer(g.index)
        for name in ["naive", "ridge", chosen]:
            m = price_metrics(g.price.values, g.target_price.values, test_preds[name][idx])
            by_cat.append({"category": cat, "model": name, **m})
    by_cat = pd.DataFrame(by_cat)
    by_cat.to_csv(REPORTS / "metrics_by_category.csv", index=False)

    totals = basket_totals(test, test_preds[chosen], qty)
    bm = basket_metrics(totals)
    print(f"\nDefault basket total ({TEST_YEAR}, {bm['weeks']} weeks): "
          f"{chosen} MAPE {bm['basket_MAPE_pct']:.2f}% (MAE Rs {bm['basket_MAE_Rs']:.0f}) | "
          f"naive MAPE {bm['naive_basket_MAPE_pct']:.2f}% (MAE Rs {bm['naive_basket_MAE_Rs']:.0f})")

    print("\nMAPE % by category (test):")
    piv = by_cat.pivot(index="category", columns="model", values="MAPE_pct")[["naive", "ridge", chosen]]
    print(piv.round(2).to_string())

    out = test[["date", "target_period", "item", "category", "price", "target_price"]].copy()
    for name, p in test_preds.items():
        out[f"pred_{name}"] = (test.price * np.exp(p)).round(2)
    out.to_csv(REPORTS / "test_predictions.csv", index=False)

    # --- 4. Final model on all labelled data, for deployment ------------------
    final_lgb = fit_lgbm(lgb_params, data, n_estimators=lgb_n) if chosen in ("lightgbm", "ensemble") else None
    final_cat = fit_cat(cat_params, data, n_estimators=cat_n) if chosen in ("catboost", "ensemble") else None
    joblib.dump({
        "kind": chosen,
        "lightgbm": final_lgb,
        "catboost": final_cat,
        "features": FEATURES,
        "cat_features": CAT_FEATURES,
        "num_features": NUM_FEATURES,
        "categories": {c: list(df[c].cat.categories) for c in CAT_FEATURES},
        "target": "log(next_price / price)",
        "trained_through": str(data.date.max().date()),
    }, MODELS / "foodprice_model.joblib")
    export_for_app(chosen, final_lgb, final_cat, df, data)

    # --- Reports ---------------------------------------------------------------
    (REPORTS / "best_params.json").write_text(json.dumps({
        "lightgbm": {**lgb_params, "n_estimators": lgb_n, "cv_mae_log": lgb_cv},
        "catboost": {**cat_params, "n_estimators": cat_n, "cv_mae_log": cat_cv},
    }, indent=2), encoding="utf-8")
    (REPORTS / "metrics.json").write_text(json.dumps({
        "split": {"train": f"<= {TRAIN_END}", "validation": VALID_YEAR, "test": TEST_YEAR,
                  "rows": {"train": len(train), "valid": len(valid), "test": len(test)}},
        "chosen_model": chosen,
        "validation": val_results,
        "test": test_results,
        "test_basket": bm,
    }, indent=2), encoding="utf-8")

    imp_model = test_models[0]
    imp = pd.Series(imp_model.booster_.feature_importance("gain"), index=FEATURES).sort_values()
    imp = imp / imp.sum() * 100
    fig, ax = plt.subplots(figsize=(7, 8))
    imp.tail(20).plot.barh(ax=ax, color="#3b6ea5")
    ax.set_xlabel("Share of total gain (%)")
    ax.set_title("LightGBM feature importance (top 20)")
    fig.tight_layout()
    fig.savefig(REPORTS / "feature_importance.png", dpi=150)
    plt.close(fig)

    t = totals.copy()
    t.index = pd.to_datetime(dict(year=2000 + t.index // 48, month=t.index % 48 // 4 + 1, day=(t.index % 4 + 1) * 7))
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(t.index, t.actual_cost, label="Actual", color="#222222", lw=2)
    ax.plot(t.index, t.pred_cost, label=f"Predicted ({chosen})", color="#d1495b", lw=1.6)
    ax.plot(t.index, t.naive_cost, label="Naive (last week)", color="#8d99ae", lw=1.2, ls="--")
    ax.set_ylabel("Weekly basket cost (Rs)")
    ax.set_title(f"Default 25-item household basket, test period {TEST_YEAR}")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(REPORTS / "basket_total_test.png", dpi=150)
    plt.close(fig)

    print(f"\nSaved model -> {MODELS / 'foodprice_model.joblib'} ({chosen}, trained through "
          f"{data.date.max().date()})")
    print(f"Reports     -> {REPORTS}   ({time.time() - t0:.0f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
