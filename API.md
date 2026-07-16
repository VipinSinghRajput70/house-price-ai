# ⚡ FastAPI prediction Service: API Documentation

This document provides technical details for the FastAPI prediction service of the **House Price AI** valuation system. The FastAPI microservice exposes the trained Random Forest model through a production-ready REST API, allowing other web applications or third-party services to query predictions programmatically.

---

## 🚀 Running the API Server

Ensure your virtual environment is active, then launch the Uvicorn server:

```bash
uvicorn api:app --reload --port 8000
```

*   **API Root:** [http://127.0.0.1:8000/](http://127.0.0.1:8000/)
*   **Interactive Swagger UI Docs:** [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
*   **Alternative ReDoc Docs:** [http://127.0.0.1:8000/redoc](http://127.0.0.1:8000/redoc)

---

## 📡 API Endpoints

### 1. Root Endpoint (`GET /`)
Returns general information about the API service and the dataset name.

*   **URL:** `/`
*   **Method:** `GET`
*   **Response (JSON):**
    ```json
    {
      "message": "House Price Prediction API",
      "dataset": "house_prices.csv",
      "currency": "INR"
    }
    ```

---

### 2. Supported Locations (`GET /locations`)
Returns the list of top 15 encoded locations that are explicitly parameterized inside the trained model.

*   **URL:** `/locations`
*   **Method:** `GET`
*   **Response (JSON):**
    ```json
    {
      "top_locations": [
        "new-delhi",
        "bangalore",
        "kolkata",
        "gurgaon",
        "ahmedabad",
        "hyderabad",
        "chennai",
        "jaipur",
        "greater-noida",
        "faridabad",
        "vadodara",
        "surat",
        "pune",
        "thane",
        "mumbai"
      ]
    }
    ```

---

### 3. House Price Prediction (`POST /predict`)
Predicts the market value of a house in INR based on physical features and location.

*   **URL:** `/predict`
*   **Method:** `POST`
*   **Headers:** `Content-Type: application/json`
*   **Request Body Fields (JSON):**

| Field | Type | Required | Default | Bounds / Options |
| :--- | :--- | :---: | :--- | :--- |
| `area_sqft` | `float` | Yes | - | `200.0` to `5000.0` |
| `bhk` | `integer` | Yes | - | `1` to `10` |
| `bathrooms` | `integer` | Yes | - | `1` to `10` |
| `balconies` | `integer` | No | `2` | `0` to `10` |
| `floor_number`| `integer` | No | `3` | `0` to `50` |
| `total_floors`| `integer` | No | `12` | `1` to `60` |
| `parking_slots`| `integer`| No | `1` | `0` to `5` |
| `furnishing` | `string` | No | `"Unfurnished"` | `"Unfurnished"`, `"Semi-Furnished"`, `"Furnished"` |
| `transaction` | `string` | No | `"Resale"` | `"Resale"`, `"New Property"`, `"Other"` |
| `location` | `string` | No | `"new-delhi"` | Any location from `/locations`, or others (fallback) |

*   **Request Example:**
    ```json
    {
      "area_sqft": 1500,
      "bhk": 3,
      "bathrooms": 3,
      "balconies": 2,
      "floor_number": 4,
      "total_floors": 10,
      "parking_slots": 1,
      "furnishing": "Semi-Furnished",
      "transaction": "Resale",
      "location": "bangalore"
    }
    ```

*   **Response (JSON):**
    ```json
    {
      "predicted_price_inr": 8545000.0,
      "currency": "INR"
    }
    ```

---

## 🛠️ Code Integration Examples

### Python (using `requests` library)

```python
import requests

url = "http://127.0.0.1:8000/predict"
payload = {
    "area_sqft": 1500,
    "bhk": 3,
    "bathrooms": 3,
    "balconies": 2,
    "floor_number": 4,
    "total_floors": 10,
    "parking_slots": 1,
    "furnishing": "Semi-Furnished",
    "transaction": "Resale",
    "location": "bangalore"
}

response = requests.post(url, json=payload)
if response.status_code == 200:
    data = response.json()
    predicted_price = data["predicted_price_inr"]
    print(f"Predicted House Value: ₹{predicted_price:,.2f} INR")
else:
    print(f"Error: {response.status_code} - {response.text}")
```

### curl CLI command

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
     -H "Content-Type: application/json" \
     -d '{
       "area_sqft": 1500,
       "bhk": 3,
       "bathrooms": 3,
       "balconies": 2,
       "floor_number": 4,
       "total_floors": 10,
       "parking_slots": 1,
       "furnishing": "Semi-Furnished",
       "transaction": "Resale",
       "location": "bangalore"
     }'
```
