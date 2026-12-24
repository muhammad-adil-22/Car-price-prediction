import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import joblib

print("Loading dataset...")
df = pd.read_csv("D:/ADIL DOCS/Python projects/Data Science Project/Dataset.csv")

print("Initial shape:", df.shape)

# -----------------------------
# CLEANING
# -----------------------------
print("Cleaning data...")

df["brand"] = df["name"].str.split().str[0]
df.drop("name", axis=1, inplace=True)

df["max_power"] = pd.to_numeric(df["max_power"], errors="coerce")

df.drop_duplicates(inplace=True)

cols = ["mileage(km/ltr/kg)", "engine", "max_power", "seats"]

for c in cols:
    df[c] = df[c].fillna(df[c].median())

print("Missing values after cleaning:\n", df.isnull().sum())

# -----------------------------
# ENCODING
# -----------------------------
df = pd.get_dummies(
    df,
    columns=["brand", "fuel", "seller_type", "transmission", "owner"],
    drop_first=True
)

print("Shape after encoding:", df.shape)

# -----------------------------
# SPLIT
# -----------------------------
X = df.drop("selling_price", axis=1)
y = df["selling_price"]

print("X shape:", X.shape)
print("y shape:", y.shape)

# -----------------------------
# TRAIN TEST SPLIT
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

print("Split done")

# -----------------------------
# SCALING
# -----------------------------
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print("Scaling done")

# -----------------------------
# TRAIN MODEL
# -----------------------------
model = LinearRegression()
model.fit(X_train, y_train)

print("Model trained")

# -----------------------------
# PREDICTIONS
# -----------------------------
y_pred = model.predict(X_test)

print("Predictions generated")

# -----------------------------
# EVALUATION (FORCED PRINT)
# -----------------------------
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\n====================")
print("MODEL EVALUATION")
print("====================")

print("MAE :", mae)
print("RMSE:", rmse)
print("R2  :", r2)

print("====================")

# -----------------------------
# SAVE MODEL
# -----------------------------
joblib.dump(model, "model.pkl")
joblib.dump(scaler, "scaler.pkl")
joblib.dump(list(X.columns), "features.pkl")

print("Model saved successfully")