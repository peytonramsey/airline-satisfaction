# Airline Passenger Satisfaction (Kaggle)

My entry for a Kaggle competition on predicting whether an airline passenger was
satisfied (`True`/`False`). The inputs are demographics, trip details, delays and
1–5 ratings for 14 parts of the service (wifi, online boarding, seat comfort, etc.).
The competition data is synthetic, generated from the original
[Airline Passenger Satisfaction](https://www.kaggle.com/datasets/teejmahal20/airline-passenger-satisfaction)
dataset. It has about 700k training rows and 300k test rows, and entries are scored
by **ROC AUC**.

<!-- TODO: competition link -->

## Approach
- **EDA and a baseline:** logistic regression on 7 hand-picked features (AUC about 0.879).
- **Gradient boosting:** LightGBM, XGBoost and CatBoost on all features, with
  delay flags, an ordinal `Class` encoding and Flight Distance frequency/target
  encodings. Each model's hyperparameters were tuned, and each was trained on the
  same 5-fold stratified CV split and averaged over 3 seeds.
- **Blend:** weights picked by a grid search on the out-of-fold predictions, so the
  leaderboard was never used to choose them.

## Results (5-fold OOF ROC AUC)

| Model                  | OOF AUC |
|------------------------|---------|
| Logistic regression    | ~0.879  |
| XGBoost                | 0.96062 |
| CatBoost               | 0.96072 |
| LightGBM               | 0.96080 |
| **Blend (0.55 LGBM / 0.45 Cat)** | **0.96096** |

The best submitted score on the Kaggle leaderboard is **0.96017** (LightGBM + XGBoost blend).

## Files
- `logistic.ipynb`, `lightgbm.ipynb`, `xgboost.ipynb`, `catboost.ipynb`: individual models
- `blend.ipynb`: OOF-weighted blend
- `*.html`: rendered reports

## Reproduce
```bash
pip install -r requirements.txt
# Download the competition data from Kaggle into data/, then run the model notebooks and blend.ipynb
```
