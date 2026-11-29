# Heart Disease Prediction

Can routine clinical features predict heart disease, and are the predicted probabilities well calibrated?

## Data

UCI Heart Disease dataset, Cleveland Clinic subset (303 patients, 13 clinical features).
Source: UCI Machine Learning Repository, https://archive.ics.uci.edu/dataset/45/heart+disease

- Target: the original `num` (0 = no disease, 1-4 = increasing severity) is made binary: 0 vs 1-4.
- 6 rows with missing `ca` or `thal` are dropped, leaving 297 patients (54% no disease, 46% disease).
- The data is downloaded by the code and never committed to this repository.

## Methods

- Preprocessing: numeric features standardised, categorical features one-hot encoded, fitted inside each fold to avoid leakage.
- Models: logistic regression (baseline) and random forest (500 trees).
- Evaluation: stratified 5-fold cross-validation (seed 42). AUROC for discrimination; Brier score and calibration curves for out-of-fold probabilities.

## Results

| Model | AUROC (mean ± SD) | AUROC range | Brier |
|---|---|---|---|
| Logistic regression | 0.901 ± 0.043 | 0.834 - 0.949 | 0.125 |
| Random forest | 0.899 ± 0.045 | 0.826 - 0.950 | 0.130 |

Both models perform equivalently; the difference is much smaller than the variation between folds. Logistic regression is preferred for interpretability. A no-skill model (predicting the base rate for everyone) would score a Brier of about 0.248.

![Calibration curves](results/calibration.png)

The logistic regression and the random forest lines follow the diagonal line closely. Since the sample size is small, the lines are less continuous, rather has a zig-zag shape. In earlier bins of lower predictions, logistic regression estimates the risk better (without over or underestimating the risks); random forest both underestimates and overestimates the risk of the heart disease. When the predicted probability of the disease is around 50%, both models underestimate the probability of the heart disease. In higher risks of cardiac arrest, both models underestimate and overestimate.

## Limitations

The sample is small (297 patients) and comes from a single centre, and the models have not been validated on external data. Patients are mostly aged 40-70, so results may not generalise to younger people. The data was collected in the 1980s, and diagnostic practice has changed since. Dropping incomplete rows assumes they are missing at random. This project is for learning and demonstration only and is not intended for clinical use.

## Reproduce

```
git clone https://github.com/zsazsa-kolby/heart-disease-prediction.git
cd heart-disease-prediction
pip install -r requirements.txt
python -m src.run
python -m pytest
```

`python -m src.run` downloads the data, runs both models and writes `results/results.csv` and `results/calibration.png`.

## Repository structure

- `src/data.py`: download, load and clean the data
- `src/run.py`: train and evaluate both models (one-command run)
- `notebooks/01_eda.ipynb`: exploratory analysis
- `notebooks/02_baseline_models.ipynb`: model development
- `tests/`: pipeline tests
- `results/`: results table and figures

Python 3.14. License: MIT.
