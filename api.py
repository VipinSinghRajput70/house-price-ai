from fastapi import FastAPI
from pydantic import BaseModel, Field
import joblib

from preprocess import FURNISHING_MAP, TRANSACTION_MAP, inputs_to_frame, load_artifacts

app = FastAPI(title="House Price Prediction API", version="2.0.0")

model = joblib.load("house_price_model.pkl")
artifacts = load_artifacts()
feature_medians = artifacts["feature_medians"]
top_locations = artifacts["top_locations"]


class HouseData(BaseModel):
    area_sqft: float = Field(..., ge=200, le=5000)
    bhk: int = Field(..., ge=1, le=10)
    bathrooms: int = Field(..., ge=1, le=10)
    balconies: int = Field(2, ge=0, le=10)
    floor_number: int = Field(3, ge=0, le=50)
    total_floors: int = Field(12, ge=1, le=60)
    parking_slots: int = Field(1, ge=0, le=5)
    furnishing: str = "Unfurnished"
    transaction: str = "Resale"
    location: str = "new-delhi"


@app.get("/")
def home():
    return {
        "message": "House Price Prediction API",
        "dataset": "house_prices.csv",
        "currency": "INR",
    }


@app.get("/locations")
def locations():
    return {"top_locations": top_locations}


@app.post("/predict")
def predict(data: HouseData):
    location_code = top_locations.index(data.location) + 1 if data.location in top_locations else 0
    model_inputs = {
        "AreaSqFt": data.area_sqft,
        "BHK": data.bhk,
        "Bathroom": data.bathrooms,
        "Balcony": data.balconies,
        "FloorNumber": data.floor_number,
        "TotalFloors": data.total_floors,
        "ParkingSlots": data.parking_slots,
        "FurnishingCode": FURNISHING_MAP.get(data.furnishing, 0),
        "TransactionCode": TRANSACTION_MAP.get(data.transaction, 2),
        "LocationCode": location_code,
    }
    input_df = inputs_to_frame(model_inputs, feature_medians)
    prediction = model.predict(input_df)

    return {
        "predicted_price_inr": float(prediction[0]),
        "currency": "INR",
    }
