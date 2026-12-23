import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestRegressor

from sklearn.model_selection import train_test_split, GridSearchCV, KFold, cross_val_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import joblib
import os
import warnings
warnings.filterwarnings("ignore")

#### 1. Load Dataset

dataset = pd.read_csv(
    "https://archive.ics.uci.edu/ml/machine-learning-databases/abalone/abalone.data",
    header=None,
    names=[
        "Sex", "Length", "Diameter", "Height",
        "Whole_weight", "Shucked_weight",
        "Viscera_weight", "Shell_weight", "Rings"
    ]
)

dataset.head()

#### 2. Inspect and clean the data

dataset.info()

dataset.describe()

print(dataset.isnull().sum())

print(dataset.duplicated().sum())

categorical_columns = ["Sex"]
numerical_columns = [
    "Length", "Diameter", "Height", "Whole_weight",
    "Shucked_weight", "Viscera_weight", "Shell_weight"
]

dataset = dataset.drop_duplicates()

#### 3. Split Train and Test Data

X = dataset[[
    "Sex", "Length", "Diameter", "Height",
    "Whole_weight", "Shucked_weight",
    "Viscera_weight", "Shell_weight"
]]

y = dataset["Rings"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)
print("y_train shape:", y_train.shape)
print("y_test shape:", y_test.shape)

#### 4. Handle Missing Values

for col in categorical_columns:
    mode_value = X_train[col].mode()[0]
    X_train[col] = X_train[col].fillna(mode_value)
    X_test[col] = X_test[col].fillna(mode_value)

for col in numerical_columns:
    median_value = X_train[col].median()
    X_train[col] = X_train[col].fillna(median_value)
    X_test[col] = X_test[col].fillna(median_value)

#### 5. Encode Categorical Data

encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)

train_category = encoder.fit_transform(X_train[["Sex"]])
test_category = encoder.transform(X_test[["Sex"]])

#### 6. Scale Numerical Predictors

scaler = StandardScaler()

train_float = scaler.fit_transform(X_train[numerical_columns])
test_float = scaler.transform(X_test[numerical_columns])

X_train_ready = np.hstack([train_category, train_float])
X_test_ready = np.hstack([test_category, test_float])

print("NaN in X_train_ready:", np.isnan(X_train_ready).sum())
print("NaN in X_test_ready:", np.isnan(X_test_ready).sum())

cv = KFold(n_splits=5, shuffle=True, random_state=42)

#### 7. Train a baseline Random Forest Regression

baseline_model = RandomForestRegressor(random_state=42)
baseline_model.fit(X_train_ready, y_train)

y_pred_baseline = baseline_model.predict(X_test_ready)

print("Baseline MAE:", mean_absolute_error(y_test, y_pred_baseline))
print("Baseline RMSE:", np.sqrt(mean_squared_error(y_test, y_pred_baseline)))
print("Baseline R2:", r2_score(y_test, y_pred_baseline))

#### 8. Tune the model using GridSearchCV with 5-fold cross-validation

param_grid = {"n_estimators": [100, 200],
    "max_depth": [None, 10, 20],
    "min_samples_leaf": [1, 2]}

grid_search = GridSearchCV(
    RandomForestRegressor(random_state=42),
    param_grid,
    cv=cv,
    scoring="neg_root_mean_squared_error",
    n_jobs=-1,
    verbose=1
)

grid_search.fit(X_train_ready, y_train)

print("Best Parameters:", grid_search.best_params_)
print("Best CV RMSE:", -grid_search.best_score_)

best_model = grid_search.best_estimator_

#### 9. Evaluate the best model on the test data

y_pred = best_model.predict(X_test_ready)

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)
train_r2 = best_model.score(X_train_ready, y_train)

print("Test MAE:", mae)
print("Test RMSE:", rmse)
print("Test R2:", r2)
print("Train R2:", train_r2)

#### 10. Model Visualization

plt.figure(figsize=(6, 4))
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Rings")
plt.ylabel("Predicted Rings")
plt.title("Actual vs Predicted - " + "Random Forest Regression")
plt.show()

plt.figure(figsize=(6, 4))
sns.histplot(y_test - y_pred, kde=True)
plt.xlabel("Prediction Error")
plt.title("Prediction Error - " + "Random Forest Regression")
plt.show()

#### 11. Feature Importance

feature_names = list(encoder.get_feature_names_out(["Sex"])) + numerical_columns

feature_importance = pd.DataFrame({
    "Feature": feature_names,
    "Importance": best_model.feature_importances_
})

feature_importance = feature_importance.sort_values(
    by="Importance", ascending=False
)

print(feature_importance)

plt.figure(figsize=(8, 5))
sns.barplot(data=feature_importance, x="Importance", y="Feature")
plt.title("Feature Importance")
plt.show()

#### 12. Save Model and Results

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

joblib.dump(best_model, "models/random_forest_regression.joblib")
joblib.dump(encoder, "models/random_forest_regression_encoder.joblib")
joblib.dump(scaler, "models/random_forest_regression_scaler.joblib")

result = pd.DataFrame({
    "Model": ["Random Forest Regression"],
    "MAE": [mae],
    "RMSE": [rmse],
    "R2": [r2],
    "Train_R2": [train_r2]
})

result.to_csv("results/random_forest_regression_result.csv", index=False)

print("Model and result saved successfully.")
