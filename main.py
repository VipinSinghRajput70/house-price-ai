import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_squared_error
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV
# -----------------------------
# Load Dataset
# -----------------------------
data = pd.read_csv("train.csv")

print("Dataset Preview:")
print(data.head())

# Remove ID
data = data.drop("Id", axis=1)

# -----------------------------
# Feature Engineering
# -----------------------------
data["HouseAge"] = data["YrSold"] - data["YearBuilt"]

# Simulated location score
np.random.seed(42)
data["LocationScore"] = np.random.randint(1,4,len(data))


# -----------------------------
# Feature Correlation Visualization
# -----------------------------
plt.figure(figsize=(10,8))
sns.heatmap(data[[
    "GrLivArea",
    "BedroomAbvGr",
    "FullBath",
    "GarageCars",
    "HouseAge",
    "LocationScore",
    "SalePrice"
]].corr(), cmap="coolwarm", annot=True)

plt.title("Feature Correlation Matrix")
plt.show()


# -----------------------------
# Train Test Split
# -----------------------------
train_df, valid_df = train_test_split(data, test_size=0.30, random_state=42)

X_train = train_df.drop("SalePrice", axis=1)
y_train = train_df["SalePrice"]

X_valid = valid_df.drop("SalePrice", axis=1)
y_valid = valid_df["SalePrice"]

# -----------------------------
# Selected Features 
# -----------------------------
selected_features = [
    "GrLivArea",
    "BedroomAbvGr",
    "FullBath",
    "GarageCars",
    "HouseAge",
    "LocationScore"
]

X_train = X_train[selected_features]
X_valid = X_valid[selected_features]

# Fill missing values
X_train.fillna(X_train.mean(), inplace=True)
X_valid.fillna(X_valid.mean(), inplace=True)


# -----------------------------
# Hyperparameter Tuning
# -----------------------------
rf = RandomForestRegressor(random_state=42)

param_grid = {
    "n_estimators": [100, 200, 300],
    "max_depth": [None, 10, 20],
    "min_samples_split": [2, 5],
    "min_samples_leaf": [1, 2]
}

grid_search = GridSearchCV(
    estimator=rf,
    param_grid=param_grid,
    cv=3,
    scoring="neg_root_mean_squared_error",
    n_jobs=-1
)

grid_search.fit(X_train, y_train)

model = grid_search.best_estimator_

print("Best Parameters:", grid_search.best_params_)

# -----------------------------
# Validation
# -----------------------------
preds = model.predict(X_valid)

rmse = np.sqrt(mean_squared_error(y_valid, preds))

print("Validation RMSE:", rmse)

# -----------------------------
# Cross Validation
# -----------------------------
scores = cross_val_score(
    model,
    X_train,
    y_train,
    cv=5,
    scoring="neg_root_mean_squared_error"
)

print("Cross Validation RMSE:", -scores.mean())

# -----------------------------
# Feature Importance
# -----------------------------
importance = model.feature_importances_

features = X_train.columns

importance_df = pd.DataFrame({
    "Feature":features,
    "Importance":importance
}).sort_values("Importance", ascending=False)

print("Top Features:")
print(importance_df)

plt.figure(figsize=(10,6))
plt.barh(importance_df["Feature"], importance_df["Importance"])
plt.gca().invert_yaxis()
plt.title("Feature Importance")
plt.show()

# -----------------------------
# Save Model
# -----------------------------
joblib.dump(model, "house_price_model.pkl", compress=3)

print("Model saved successfully.")