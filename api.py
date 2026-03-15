from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd

app = FastAPI()

# Load trained model
model = joblib.load("house_price_model.pkl")


# ---------------------
# Input Schema
# ---------------------
class HouseData(BaseModel):
    GrLivArea: float
    BedroomAbvGr: int
    FullBath: int
    GarageCars: int
    HouseAge: int
    LocationScore: int


# ---------------------
# Home Endpoint
# ---------------------
@app.get("/")
def home():
    return {"message": "House Price Prediction API"}


# ---------------------
# Prediction Endpoint
# ---------------------
@app.post("/predict")
def predict(data: HouseData):

    df = pd.DataFrame([data.dict()])

    prediction = model.predict(df)

    return {
        "predicted_price": float(prediction[0])
    }