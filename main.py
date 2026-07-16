import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split

from preprocess import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    load_prepared_dataset,
    save_artifacts,
)

print("Loading and preparing house_prices.csv...")
data, top_locations, medians = load_prepared_dataset()
save_artifacts(top_locations, medians)

print("Dataset Preview:")
print(data[["Title", "location", "AreaSqFt", "BHK", TARGET_COLUMN]].head())
print(f"Training rows after cleaning: {len(data):,}")

train_df, valid_df = train_test_split(data, test_size=0.30, random_state=42)

X_train = train_df[FEATURE_COLUMNS]
y_train = train_df[TARGET_COLUMN]
X_valid = valid_df[FEATURE_COLUMNS]
y_valid = valid_df[TARGET_COLUMN]

plt.figure(figsize=(10, 8))
sns.heatmap(
    data[FEATURE_COLUMNS + [TARGET_COLUMN]].corr(),
    cmap="coolwarm",
    annot=True,
    fmt=".2f",
)
plt.title("Feature Correlation Matrix")
plt.tight_layout()
plt.savefig("feature_correlation.png", dpi=120)
plt.close()

print("Running hyperparameter search on a sample...")
search_sample = train_df.sample(n=min(25000, len(train_df)), random_state=42)
X_search = search_sample[FEATURE_COLUMNS]
y_search = search_sample[TARGET_COLUMN]

rf = RandomForestRegressor(random_state=42, n_jobs=-1)
param_grid = {
    "n_estimators": [100, 200],
    "max_depth": [20, 25, None],
    "min_samples_split": [2, 5],
    "min_samples_leaf": [1, 2],
}

grid_search = GridSearchCV(
    estimator=rf,
    param_grid=param_grid,
    cv=3,
    scoring="neg_root_mean_squared_error",
    n_jobs=-1,
)
grid_search.fit(X_search, y_search)
print("Best Parameters:", grid_search.best_params_)

print("Training final model on full training split...")
model = RandomForestRegressor(**grid_search.best_params_, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

preds = model.predict(X_valid)
rmse = float(np.sqrt(mean_squared_error(y_valid, preds)))
mae = float(mean_absolute_error(y_valid, preds))
r2 = float(r2_score(y_valid, preds))

print("Validation RMSE:", rmse)
print("Validation MAE:", mae)
print("Validation R2:", r2)

metrics = {
    "r2_score": r2,
    "rmse": rmse,
    "mae": mae,
    "validation_samples": int(len(y_valid)),
    "training_samples": int(len(y_train)),
    "total_samples": int(len(data)),
    "algorithm": "Random Forest Regressor",
    "dataset": "house_prices.csv",
    "currency": "INR",
    "best_params": grid_search.best_params_,
    "top_locations": top_locations,
}
with open("model_metrics.json", "w", encoding="utf-8") as handle:
    json.dump(metrics, handle, indent=2)

scores = cross_val_score(
    model,
    X_train,
    y_train,
    cv=5,
    scoring="neg_root_mean_squared_error",
)
print("Cross Validation RMSE:", float(-scores.mean()))

importance_df = pd.DataFrame(
    {
        "Feature": model.feature_names_in_,
        "Importance": model.feature_importances_,
    }
).sort_values("Importance", ascending=False)

print("Top Features:")
print(importance_df)

plt.figure(figsize=(10, 6))
plt.barh(importance_df["Feature"], importance_df["Importance"])
plt.gca().invert_yaxis()
plt.title("Feature Importance")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=120)
plt.close()

joblib.dump(model, "house_price_model.pkl", compress=3)
print("Model saved successfully.")
