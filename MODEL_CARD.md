# Model card: heart disease prediction

## Model details
- Logistic regression (preferred) and random forest (500 trees), scikit-learn 1.9.1.
- Inputs: 13 clinical features (age, sex, chest pain type, resting blood pressure, cholesterol, fasting blood sugar, resting ECG, maximum heart rate, exercise-induced angina, ST depression, ST slope, number of major vessels, thalassemia).
- Output: predicted probability of heart disease (angiographic narrowing, `num` > 0).

## Intended use
Learning and demonstration of a reproducible clinical prediction workflow: preprocessing inside cross-validation, discrimination and calibration.

## Out-of-scope use
Not for diagnosis, screening or any clinical decision. Not validated outside the training data.

## Training and evaluation data
UCI Heart Disease, Cleveland subset: 297 patients after dropping 6 with missing values; 46% with disease.

## Evaluation
Stratified 5-fold cross-validation (seed 42), out-of-fold predictions.
- Logistic regression: AUROC 0.901 ± 0.043, Brier 0.125
- Random forest: AUROC 0.899 ± 0.045, Brier 0.130

## Limitations and risks
- Small, single-centre sample from the 1980s; no external validation.
- Mostly aged 40-70; performance in younger or other populations is unknown.
- Performance across subgroups (sex, age group) has not been assessed.
- Complete-case analysis assumes missing values are random.