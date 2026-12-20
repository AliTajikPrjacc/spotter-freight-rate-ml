# Freight Rate Prediction

[![CI](https://github.com/AliTajikPrjacc/spotter-freight-rate-ml/actions/workflows/ci.yml/badge.svg)](https://github.com/AliTajikPrjacc/spotter-freight-rate-ml/actions/workflows/ci.yml)

This project explores historical freight-load data and predicts posted load rates for validation loads and a fixed December lane. It compares a simple equipment-based baseline with machine-learning models, then produces validated prediction files and a December rate chart.

## Approach

- **Data:** 48,000 labeled loads from January–October 2025 and 12,000 validation loads for November–December. A separate 31-day December chart input contains the fixed Lexington-to-Fort Wayne lane.
- **Cleaning:** Training examples with rate-per-mile outside `[1, 4]` are excluded from model fitting. Negative weights are set to missing; numeric missing values are median-imputed inside each model pipeline. The October holdout is scored both with all rows and with outliers excluded.
- **Validation:** Models are first trained on January–September and evaluated on October 2025. This chronological split tests forward-in-time performance. The selected model is then retrained on cleaned January–October data for final predictions.
- **Model:** HistGradientBoostingRegressor predicting `log(posted_rate)` performed best on the clean October holdout. Ridge regression, Random Forest, and an equipment-median rate-per-mile baseline were also compared. City/lane target encoding did not improve the holdout; removing `market_index` and `quote_signal` improved clean-October MAE by $3.81 ($60.57 → $56.76) on ablation evidence. Final features exclude those two fields and use train-derived city coordinates for the December chart input.

## Results

October holdout metrics (4,853 rows overall; 4,774 rows after excluding RPM outliers):

| Model | Scoring set | MAE | RMSE | MAPE |
|---|---|---:|---:|---:|
| Equipment-median baseline | All October rows | $231.31 | $683.88 | 10.93% |
| Equipment-median baseline | Clean October rows | $172.97 | $257.52 | 8.11% |
| Tuned HistGradientBoosting | All October rows | $116.91 | $651.11 | 5.44% |
| Tuned HistGradientBoosting | Clean October rows | $56.56 | $80.83 | 2.51% |

The large all-row RMSE is driven by the small number of extreme holdout rates. The tuned model uses a learning rate of `0.04`, 31 leaf nodes, and a 20-row minimum leaf size; its October advantage is modestly tuned on that single holdout, so performance should be checked on later data.

The December chart shows a modest, repeating weekly pattern in model predictions: rates tend to peak around Thursday and dip around Sunday/Monday. Across the 31 dates, predicted rates range from about $776 to $795 (roughly $2.16–$2.21 per mile). These are model predictions for one fixed lane, not observed December prices.

![December predicted rates for the fixed Lexington to Fort Wayne lane](scorer_results/candidate_december.png)

## Tech stack
Python · scikit-learn · pandas · NumPy · matplotlib

## How to run

Run commands from the project root. On Windows PowerShell:

1. Create and activate a virtual environment, then install dependencies:

   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install -r requirements.txt
   ```

2. Place the input CSVs in the project root, alongside the scripts:
   `train-test.csv`, `validation.csv`, `validation-predictions-template.csv`, and `december-chart-inputs.csv`.

3. Run the scripts in order:

   ```powershell
   python eda.py
   python baseline.py
   python model_comparison.py
   python generate_final_predictions.py
   python score.py --predictions validation_predictions.csv --december-predictions december-chart-inputs.csv
   ```

The final-prediction script writes `validation_predictions.csv` in template ID order and fills `predicted_rate` in `december-chart-inputs.csv`. The scorer validates both and creates `scorer_results/candidate_december.png`.

## Limitations

- Model tuned/selected on one October holdout, so headline metric may be optimistic.
- Tree model can’t extrapolate time trend into Nov–Dec; October showed underprediction drift.
- Clean-October metrics exclude RPM outliers; all-row metrics reported alongside.

## Files

- `eda.py` — exploratory summaries, outliers, correlations, lane/weight checks, and train-validation comparison.
- `baseline.py` — equipment-median rate-per-mile baseline and October metrics.
- `model_comparison.py` — chronological holdout comparison, feature ablations, small HGB tuning sweep, error analysis, and December coordinate-mapping check.
- `generate_final_predictions.py` — retrains the selected HGB model on cleaned January–October data and generates validation and December predictions.
- `score.py` — validates output formats and values, then generates the December chart.
    Score.py was provided by Spotter as the official scorer and was not written by me.
- `requirements.txt` — Python package dependencies.

---

**Author:** Ali Usman Tajik — software engineer (full-stack, AI/ML, DevSecOps), Mardan, Pakistan.  
**Contact:** aliktajik@gmail.com · [LinkedIn](https://www.linkedin.com/in/ali-tajik-b6a3ba3aa) · [GitHub](https://github.com/AliTajikPrjacc)
