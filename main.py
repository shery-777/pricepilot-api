from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd
import numpy as np
import os

app = FastAPI(title="Car Price Prediction API")

MODEL_DIR = "models"


# ============================
# REQUEST SCHEMA
# ============================

class CarInput(BaseModel):

    car_name: str
    year: int
    mileage: int
    engine: int
    transmission: str
    fuel: str
    registered_city: str
    body_type: str
    color: str


# ============================
# SAFE TRANSFORM
# ============================

def safe_transform(encoder, values):

    try:
        return encoder.transform(values)

    except ValueError:

        most_frequent = encoder.classes_[0]

        return np.full(len(values), encoder.transform([most_frequent])[0])


# ============================
# PREDICT FUNCTION
# ============================

def predict_price(car_name, features_dict):

    model_path = f"{MODEL_DIR}/{car_name}.pkl"

    if not os.path.exists(model_path):
        raise ValueError("Model not found for this car")

    data = joblib.load(model_path)

    rf = data["rf"]
    gb = data["gb"]
    xgb = data["xgb"]
    encoders = data["encoders"]
    cols = data["features"]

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

    # Add missing columns
    for c in cols:

        if c not in X.columns:

            if c in encoders:
                X[c] = encoders[c].classes_[0]
            else:
                X[c] = 0

    # Encode categorical
    for c in encoders:

        X[c] = safe_transform(encoders[c], X[c].astype(str))

    X = X[cols]

    pred = (
        0.2 * rf.predict(X) +
        0.2 * gb.predict(X) +
        0.6 * xgb.predict(X)
    )

    price = int(np.expm1(pred)[0])

    return price


# ============================
# API ENDPOINT
# ============================

@app.post("/predict")

def predict(data: CarInput):

    try:

        features = {
            "year": data.year,
            "mileage": data.mileage,
            "engine": data.engine,
            "transmission": data.transmission,
            "fuel": data.fuel,
            "registered_city": data.registered_city,
            "body_type": data.body_type,
            "color": data.color
        }

        price = predict_price(data.car_name, features)

        return {
            "car": data.car_name,
            "predicted_price": price,
            "currency": "PKR"
        }

    except Exception as e:

        raise HTTPException(status_code=500, detail=str(e))