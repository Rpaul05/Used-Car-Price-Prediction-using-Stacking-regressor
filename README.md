# Used Car Price Prediction using Stacking Regressor

Estimating used car prices in India by blending Random Forest, Gradient Boosting and XGBoost under a Ridge meta-model, using 15,244 CarDekho listings.

```
Level 0:  Random Forest    Gradient Boosting    XGBoost
                 \               |               /
                  out-of-fold predictions (5 folds)
                                 |
Level 1:                 Ridge regression  ->  price
```

## Results (3,049 unseen cars)

| Model | R² | MAE (₹) | RMSE (₹) | MAPE |
|---|---|---|---|---|
| Random Forest (tuned) | 0.930 | 93,469 | 205,868 | 12.5% |
| Gradient Boosting (tuned) | 0.927 | 94,888 | 210,241 | 12.4% |
| XGBoost (tuned) | 0.930 | 93,011 | 206,741 | 12.2% |
| Simple average of the three | 0.933 | 92,079 | 201,259 | 12.2% |
| **Stacking (Ridge)** | **0.932** | **92,531** | **203,162** | **12.2%** |

- The stack beats every base model, but only slightly
- A simple average does just as well, because the base models' errors are 93–97% correlated
- **Main price drivers:** engine power, vehicle age and car model

![Model comparison](images/model_comparison.png)
![Depreciation curves](images/depreciation_curves.png)
![Feature importance](images/feature_importance.png)

## Workflow

1. **Cleaning** – 167 duplicate listings removed, impossible seat counts fixed, units parsed
2. **EDA** – price drivers, depreciation by brand, fuel economy
3. **Train/test split** – 80/20
4. **Feature engineering** – target encoding for brand and model, usage and power ratios, log target
5. **Training** – three level-0 base learners
6. **Tuning** – a randomised search for each base learner, `RidgeCV` for the meta-model
7. **Evaluation** – stack against base models and a simple average
8. **Inference** – `predict_price()` accepts raw values such as `"1197 CC"`

## Run it

```bash
pip install -r requirements.txt
jupyter notebook notebooks/used_car_price_stacking.ipynb
```

**Tech stack:** Python, pandas, NumPy, Matplotlib, seaborn, scikit-learn, XGBoost
