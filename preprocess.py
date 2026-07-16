import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

DATASET_PATH = Path(__file__).resolve().parent / "house_prices.csv.gz"
ARTIFACTS_PATH = Path(__file__).resolve().parent / "model_artifacts.json"

FEATURE_COLUMNS = [
    "AreaSqFt",
    "BHK",
    "Bathroom",
    "Balcony",
    "FloorNumber",
    "TotalFloors",
    "ParkingSlots",
    "FurnishingCode",
    "TransactionCode",
    "LocationCode",
]

FURNISHING_MAP = {"Unfurnished": 0, "Semi-Furnished": 1, "Furnished": 2}
TRANSACTION_MAP = {"Resale": 0, "New Property": 1, "Other": 2, "Rent/Lease": 3}
TARGET_COLUMN = "SalePrice"


def parse_amount(value):
    if pd.isna(value):
        return np.nan
    text = str(value).strip().lower()
    match = re.search(r"([\d.]+)", text)
    if not match:
        return np.nan
    amount = float(match.group(1))
    if "cr" in text:
        return amount * 1e7
    if "lac" in text or "lakh" in text:
        return amount * 1e5
    return amount


def parse_area(value):
    if pd.isna(value):
        return np.nan
    match = re.search(r"([\d.]+)", str(value))
    return float(match.group(1)) if match else np.nan


def parse_bhk(title):
    match = re.search(r"(\d+)\s*BHK", str(title), re.IGNORECASE)
    return int(match.group(1)) if match else np.nan


def parse_count(value):
    if pd.isna(value):
        return np.nan
    text = str(value)
    if "> 10" in text:
        return 10
    match = re.match(r"(\d+)", text)
    return int(match.group(1)) if match else np.nan


def parse_floor(value):
    if pd.isna(value):
        return np.nan, np.nan
    text = str(value)
    if "Ground" in text:
        floor_number = 0
    else:
        match = re.match(r"(\d+)", text)
        floor_number = int(match.group(1)) if match else np.nan
    total_match = re.search(r"out of (\d+)", text)
    total_floors = int(total_match.group(1)) if total_match else np.nan
    return floor_number, total_floors


def parse_parking(value):
    if pd.isna(value):
        return 0
    match = re.search(r"(\d+)", str(value))
    return min(int(match.group(1)), 5) if match else 0


def build_location_codes(locations, top_locations):
    lookup = {city: index + 1 for index, city in enumerate(top_locations)}
    return locations.apply(lambda city: lookup.get(city, 0))


def engineer_features(df, top_locations=None):
    data = df.copy()
    data[TARGET_COLUMN] = data["Amount(in rupees)"].apply(parse_amount)
    data["CarpetAreaSqFt"] = data["Carpet Area"].apply(parse_area)
    data["SuperAreaSqFt"] = data["Super Area"].apply(parse_area)
    data["AreaSqFt"] = data["CarpetAreaSqFt"].fillna(data["SuperAreaSqFt"])
    data["BHK"] = data["Title"].apply(parse_bhk)
    data["Bathroom"] = data["Bathroom"].apply(parse_count)
    data["Balcony"] = data["Balcony"].apply(parse_count)

    floor_data = data["Floor"].apply(parse_floor)
    data["FloorNumber"] = floor_data.apply(lambda item: item[0])
    data["TotalFloors"] = floor_data.apply(lambda item: item[1])
    data["ParkingSlots"] = data["Car Parking"].apply(parse_parking)
    data["FurnishingCode"] = data["Furnishing"].map(FURNISHING_MAP)
    data["TransactionCode"] = data["Transaction"].map(TRANSACTION_MAP)

    if top_locations is None:
        top_locations = (
            data["location"].value_counts().head(15).index.tolist()
        )
    data["LocationCode"] = build_location_codes(data["location"], top_locations)
    return data, top_locations


def clean_training_data(data):
    cleaned = data.dropna(subset=[TARGET_COLUMN, "AreaSqFt", "BHK", "Bathroom"]).copy()
    low_price, high_price = cleaned[TARGET_COLUMN].quantile([0.01, 0.99])
    cleaned = cleaned[
        (cleaned[TARGET_COLUMN] >= low_price)
        & (cleaned[TARGET_COLUMN] <= high_price)
        & (cleaned["AreaSqFt"] >= 200)
        & (cleaned["AreaSqFt"] <= 5000)
    ]
    return cleaned


def fill_feature_defaults(frame, medians):
    filled = frame.copy()
    for column in FEATURE_COLUMNS:
        filled[column] = filled[column].fillna(medians[column])
    return filled


def compute_feature_medians(data):
    return {column: float(data[column].median()) for column in FEATURE_COLUMNS}


def inputs_to_frame(inputs, medians):
    row = {column: medians[column] for column in FEATURE_COLUMNS}
    row.update(inputs)
    return pd.DataFrame([row], columns=FEATURE_COLUMNS)


def format_inr(amount):
    if amount >= 1e7:
        return f"₹{amount / 1e7:.2f} Cr"
    if amount >= 1e5:
        return f"₹{amount / 1e5:.2f} Lac"
    return f"₹{amount:,.0f}"


def load_artifacts():
    if not ARTIFACTS_PATH.exists():
        return None
    with ARTIFACTS_PATH.open(encoding="utf-8") as handle:
        return json.load(handle)


def save_artifacts(top_locations, medians):
    payload = {
        "dataset": "house_prices.csv",
        "currency": "INR",
        "target_column": TARGET_COLUMN,
        "feature_columns": FEATURE_COLUMNS,
        "top_locations": top_locations,
        "feature_medians": medians,
        "furnishing_options": list(FURNISHING_MAP.keys()),
        "transaction_options": ["Resale", "New Property", "Other"],
    }
    with ARTIFACTS_PATH.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    return payload


def load_prepared_dataset():
    raw = pd.read_csv(DATASET_PATH)
    engineered, top_locations = engineer_features(raw)
    cleaned = clean_training_data(engineered)
    medians = compute_feature_medians(cleaned)
    cleaned = fill_feature_defaults(cleaned, medians)
    return cleaned, top_locations, medians
