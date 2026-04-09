# ============================================
# FULL CAR PRICE PIPELINE (RF + GB + XGB)
# Train + Predict in ONE file
# Only cars with 2000+ entries
# ============================================

import pandas as pd
import numpy as np
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from xgboost import XGBRegressor


# ============================================
# SETTINGS
# ============================================

DATA_PATH ="cleaned_dataset_2000_plus_only.csv"
TARGET = "Price"
CAR_COL = "Title"

os.makedirs("models", exist_ok=True)


# ============================================
# OUTLIER REMOVAL (STRONGER)
# ============================================

def remove_outliers(df, col):

    Q1 = df[col].quantile(0.10)
    Q3 = df[col].quantile(0.90)

    return df[(df[col] >= Q1) & (df[col] <= Q3)]


# ============================================
# ENCODING
# ============================================

def encode_features(X):

    encoders = {}

    # Known numeric columns
    numeric_cols = ['Model Year', 'Mileage', 'Engine Capacity', 'Car Age', 'Dollar Rate']

    for c in X.columns:
        if c not in numeric_cols:
            le = LabelEncoder()
            X[c] = le.fit_transform(X[c].astype(str))
            encoders[c] = le

    return X, encoders


# ============================================
# TRAIN ONE CAR
# ============================================

def train_one_car(car_df, car_name):

    print(f"\nTraining: {car_name}")

    car_df = car_df.replace('Not Available', np.nan)
    car_df = car_df.dropna()

    car_df = remove_outliers(car_df, TARGET)

    # log transform
    car_df["log_price"] = np.log1p(car_df[TARGET])

    y = car_df["log_price"]
    X = car_df.drop(columns=[TARGET, "log_price", CAR_COL])

    # Convert numeric columns to float
    numeric_cols = ['Model Year', 'Mileage', 'Engine Capacity', 'Car Age', 'Dollar Rate']
    for col in numeric_cols:
        if col in X.columns:
            X[col] = pd.to_numeric(X[col], errors='coerce')

    X = X.dropna()

    X, encoders = encode_features(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # -----------------------
    # MODELS
    # -----------------------

    rf = RandomForestRegressor(
        n_estimators=150,
        max_depth=15,
        min_samples_leaf=3,
        n_jobs=-1
    )

    gb = GradientBoostingRegressor(
        n_estimators=400,
        learning_rate=0.05
    )

    xgb = XGBRegressor(
        n_estimators=350,
        learning_rate=0.05,
        max_depth=8,
        subsample=0.8,
        colsample_bytree=0.8,
        tree_method="hist",
        n_jobs=-1
    )

    # -----------------------
    # TRAIN
    # -----------------------

    rf.fit(X_train, y_train)
    gb.fit(X_train, y_train)
    xgb.fit(X_train, y_train)

    # -----------------------
    # ENSEMBLE PRED
    # -----------------------

    pred = (
        0.2 * rf.predict(X_test) +
        0.2 * gb.predict(X_test) +
        0.6 * xgb.predict(X_test)
    )

    pred_price = np.expm1(pred)
    true_price = np.expm1(y_test)

    mae = mean_absolute_error(true_price, pred_price)
    r2 = r2_score(true_price, pred_price)

    print("MAE PKR:", int(mae))
    print("R2:", round(r2, 3))

    joblib.dump({
        "rf": rf,
        "gb": gb,
        "xgb": xgb,
        "encoders": encoders,
        "features": X.columns.tolist()
    }, f"models/{car_name}.pkl")


# ============================================
# TRAIN ALL CARS
# ============================================

def train_all():

    df = pd.read_csv(DATA_PATH)

    print("Original rows:", len(df))

    counts = df[CAR_COL].value_counts()

    valid_cars = counts[counts >= 2000].index

    print("\nCars selected (2000+ entries):")
    print(list(valid_cars))

    for car in valid_cars:
        train_one_car(df[df[CAR_COL] == car].copy(), car)

    print("\n✅ ALL MODELS SAVED")


# ============================================
# PREDICT
# ============================================

def safe_transform(encoder, values):
    """Transform values, handling unknown labels by assigning the most frequent class."""
    try:
        return encoder.transform(values)
    except ValueError:
        # Handle unknown labels by assigning the most frequent class
        most_frequent = encoder.classes_[0]
        return np.full(len(values), encoder.transform([most_frequent])[0])

def predict(car_name, features_dict):

    data = joblib.load(f"models/{car_name}.pkl")

    rf = data["rf"]
    gb = data["gb"]
    xgb = data["xgb"]
    encoders = data["encoders"]
    cols = data["features"]

    # Map input keys to correct column names
    key_mapping = {
    "year": "Model Year",
    "mileage": "Mileage",
    "engine": "Engine Capacity",
    "transmission": "Transmission",
    "fuel": "Fuel Type",
    "registered_city": "Registered City",
    "body_type": "Body Type",
    "color": "Color"
}

    mapped_features = {}
    for k, v in features_dict.items():
        if k in key_mapping:
            mapped_features[key_mapping[k]] = v
        else:
            mapped_features[k] = v

    X = pd.DataFrame([mapped_features])

    # Add missing columns with default values
    for c in cols:
        if c not in X.columns:
            if c in encoders:
                X[c] = encoders[c].classes_[0]  # Use most frequent class instead of 'Unknown'
            else:
                X[c] = 0  # Default for numeric

    for c in encoders:
        X[c] = safe_transform(encoders[c], X[c].astype(str))

    X = X[cols]

    pred = (
        0.2 * rf.predict(X) +
        0.2 * gb.predict(X) +
        0.6 * xgb.predict(X)
    )

    price = int(np.expm1(pred)[0])

    print("\nPredicted Price:")
    print("PKR:", price)


# ============================================
# MAIN
# ============================================

if __name__ == "__main__":

    train_all()

    # example test
    predict(
    "Honda Civic",
    {
        "year": 2020,
        "mileage": 35000,
        "engine": 1800,
        "transmission": "Automatic",
        "fuel": "Petrol",
        "registered_city": "Lahore",
        "body_type": "Sedan",
        "color": "White"
    }
)



