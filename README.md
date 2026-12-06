# 🛒 FoodPrice LK

**Predicting next week's retail prices of essential foods in Sri Lanka, and what a household's weekly food basket will cost.**

🌐 **Live app:** https://foodpricelkgit-3bfktnebmsdwiuww7k5shq.streamlit.app/<br>
📊 **Dataset (Kaggle):** https://www.kaggle.com/datasets/malkiweerasinghe/sri-lanka-weekly-food-retail-prices-2020-2026

> The app is hosted on Streamlit Community Cloud. If it has been idle it may show a
> "wake up" screen. Click the button and wait about a minute.

---

## What it does

Food prices in Sri Lanka change every week. FoodPrice LK uses seven years of official weekly
market prices to forecast **next week's price** of 99 foods in Colombo and lets a user:

1. **Set their household size.** Typical weekly quantities are pre-filled and scale with it.
2. **Choose items and amounts.** Browse 11 food groups as picture cards showing the price now and the forecast.
3. **See next week's basket cost.** The current cost, the predicted cost, a likely range and a monthly estimate, with a CSV download.

It also has a **Check a price** page (price history, forecast and a buy-now-or-wait tip),
**Price alerts** (foods expected to rise or fall most) and a **How it works** page.

## Dataset

| | |
|---|---|
| **Source** | Department of Census and Statistics (DCS), Sri Lanka: *Open Market Weekly Average Retail Prices*, Colombo District ([statistics.gov.lk](http://www.statistics.gov.lk/)) |
| **Raw data** | 325 weekly PDF reports, January 2020 to November 2026 (`data/raw/`) |
| **Cleaned dataset** | [`data/processed/clean_weekly_prices.csv`](data/processed/clean_weekly_prices.csv): 32,868 rows, 99 food items, one row per item per reporting week |
| **Published dataset** | [Kaggle: Sri Lanka Weekly Food Retail Prices 2020-2026](https://www.kaggle.com/datasets/malkiweerasinghe/sri-lanka-weekly-food-retail-prices-2020-2026), with the full data card (source, columns, cleaning steps, limitations) |
| **Model features** | [`data/processed/features.csv`](data/processed/features.csv) |

DCS publishes four reports a month (weeks 1 to 4, dated the 7th, 14th, 21st and 28th). The PDFs were
parsed with `pdfplumber`. Items were kept if they had a single unit and at least 95% coverage.
For weeks without a report, the price comes from the "previous week" column of the next DCS
report (601 rows) or is carried forward for up to 4 weeks (165 rows); 7 rows stay missing.
Every row records how its price was obtained (`price_source`: 32,095 observed).

**Limitations:** prices are Colombo open-market averages and may differ elsewhere or in
supermarkets; a few weekly reports were never published (mostly the April New Year week);
default basket quantities are illustrative, not official consumption weights.

## Model

| Step | Choice |
|---|---|
| Target | Next week's relative change, `log(next price / current price)` |
| Features | 29 inputs: lagged prices (1 to 48 weeks) and rolling averages as ratios to the current price, volatility, market-wide and category momentum, the week's min to max range, calendar (month, Avurudu, December), item and category |
| Split (by time) | Train 2020 to 2024 · Validation 2025 · **Test 2026** (held out until the end) |
| Baselines | Naive (next week = this week), 4-week moving average, Ridge regression |
| Complex models | **LightGBM**, CatBoost, and their average (voting ensemble) |
| Tuning | Optuna (TPE), expanding-window time-series CV (validate 2023, 2024, 2025), early stopping |
| Selection | Best validation MAE, which was **LightGBM**; then tested once on 2026 and refit on all data |

### Results on unseen 2026 weeks

| Model | MAE (Rs) | MAPE | MASE | Up/down correct |
|---|---|---|---|---|
| Naive: next week = this week | 24.19 | 2.99% | 1.000 | n/a |
| 4-week moving average | 36.04 | 4.84% | 1.490 | 51.7% |
| Ridge regression | 24.92 | 3.01% | 1.030 | 54.4% |
| **LightGBM (deployed)** | **23.76** | **2.90%** | **0.982** | **58.7%** |
| CatBoost | 23.58 | 2.87% | 0.975 | 57.9% |
| Ensemble | 23.43 | 2.86% | 0.969 | 59.2% |

For the default 25-item household basket, the predicted weekly total was off by **1.07%**
(naive: 1.16%). Weekly food prices are close to a random walk, so the gain over "same as
last week" is modest. The model's value is mostly in volatile items (vegetables, fruits,
spices) and in predicting the direction of change. Full metrics are in [`reports/`](reports/).

## Project structure

```
FoodPriceLK/
├── app.py                     # Streamlit app
├── src/
│   ├── extract_prices.py      # DCS PDFs -> data/processed/weekly_prices.csv
│   ├── prepare_data.py        # cleaning, missing values, features, basket.json
│   ├── model_utils.py         # feature transforms shared by training and the app
│   └── train.py               # tuning, evaluation, final model, reports
├── data/
│   ├── raw/<year>/            # DCS weekly report PDFs
│   └── processed/             # extracted, cleaned and feature datasets, basket.json
├── models/                    # lgbm_model.txt + model_meta.json (used by the app)
├── reports/                   # metrics, best parameters, test predictions, charts
├── assets/items/              # item photos (400×400 JPEG)
├── requirements.txt           # app dependencies (used for deployment)
├── requirements-dev.txt       # + data preparation and training dependencies
└── packages.txt               # system package for LightGBM on Streamlit Cloud
```

## Run it locally

Requires **Python 3.11**.

```bash
git clone https://github.com/MalkiWeerasinghe/FoodPriceLK.git
cd FoodPriceLK
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501. The trained model and processed data are included,
so no training is needed to run it.

### Rebuild the data and retrain (optional)

```bash
pip install -r requirements-dev.txt
python src/extract_prices.py      # parse the PDFs (~10 min)
python src/prepare_data.py        # clean data, build features and basket.json
python src/train.py               # tune, evaluate and save the model (~15 min)
```

To update the forecast when DCS publishes a new report, add the PDF to `data/raw/<year>/` and
run the first two commands. The app then predicts the following week.

## Deployment

Deployed on **Streamlit Community Cloud** from this repository (`main` branch, `app.py`,
Python 3.11). Every push to `main` redeploys the app automatically.

## Credits

- Price data: Department of Census and Statistics, Sri Lanka.
- Item photos: see [`assets/items/CREDITS.md`](assets/items/CREDITS.md).

*This is a student project for the CM3720 Machine Learning module. It is not an official DCS product,
and predictions are estimates.*
