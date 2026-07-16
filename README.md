# 🏠 House Price AI: Premium Property Valuation System

[![Python Version](https://img.shields.io/badge/python-3.10%20%7C%203.12-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.135%2B-green.svg)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.55.0-red.svg)](https://streamlit.io/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.8.0-orange.svg)](https://scikit-learn.org/)
[![Docker](https://img.shields.io/badge/Docker-Supported-blue.svg)](https://www.docker.com/)
[![Deploy to Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io/deploy?repository=VipinSinghRajput70/house-price-ai&branch=main&mainModule=app.py)

A premium, production-grade **Machine Learning powered real estate valuation system**. The system provides interactive property pricing estimates, feature analysis, and explainable AI insights (SHAP explanation maps) using a trained Random Forest model.

---

## 🚀 Live Demo

You can interact with the live deployed application here:
👉 **[Live Streamlit Valuation App](https://house-price-ai.streamlit.app)** (Deploy using the button above or configure it on Streamlit Community Cloud)

---

## 🌟 Key Features

*   **🔮 Sleek Streamlit Web App:** A tabbed user interface featuring custom typography, a modern responsive layout, linear gradient titles, and glassmorphism metric cards.
*   **⚡ High-Performance FastAPI API:** RESTful API exposing a `/predict` endpoint, complete with Pydantic schemas and auto-generated Swagger documentation. See the [API Documentation](API.md) for details.
*   **🧠 Explainable AI (SHAP):** Real-time waterfall plots showing how individual property features affect predictions relative to the base value.
*   **📊 Model Insights:** Interactive relative feature importance charts to show what factors drive home values.
*   **🐳 Containerized Deployment:** Production-ready `Dockerfile` to build and deploy the entire application environment instantly.

---

## 📐 System Architecture

The workflow of the application from user input to prediction and explanation:

```mermaid
graph TD
    User([User / Client]) -->|Interacts| UI[Streamlit Web App]
    UI -->|Adjusts parameters| Sidebar[Sidebar Controls]
    Sidebar -->|Property Details| Preprocess[Preprocessing Engine]
    Preprocess -->|Numeric Features| Model[Random Forest Regressor]
    Model -->|Predicts Price| UI
    Model -->|SHAP Explanations| SHAP[SHAP Explainer]
    SHAP -->|Waterfall Plot| UI
    
    API[FastAPI Microservice] -->|Receives POST /predict| Preprocess
    Preprocess -->|Encoded Inputs| Model
    Model -->|Price JSON| API
```

---

## 📂 Cleaned Project Structure

The project has been cleaned of unused data artifacts to maintain a lightweight codebase:

```text
advance_house_price/
├── .github/workflows/
│   └── ml_pipeline.yml         # CI/CD training and API checks
├── app.py                      # Premium Streamlit Dashboard UI
├── api.py                      # RESTful FastAPI Prediction service
├── main.py                     # ML pipeline: grid-search, tuning, & training
├── requirements.txt            # Package dependencies
├── Dockerfile                  # Container packaging
├── house_price_model.pkl       # Trained Random Forest Model binary
├── house_prices.csv              # Indian property listings dataset
├── preprocess.py                 # Shared feature engineering helpers
├── API.md                      # Detailed API Documentation
└── README.md                   # System documentation
```

---

## ⚡ How to Setup & Run

### 1. Prerequisites & Virtual Environment

Ensure you have **Python 3.10+** installed. In the project root, create and activate a virtual environment:

**Windows (PowerShell):**
```powershell
# Create venv
python -m venv venv

# Activate venv
.\venv\Scripts\Activate.ps1

# Install requirements
pip install -r requirements.txt
```

**Linux / macOS:**
```bash
# Create venv
python3 -m venv venv

# Activate venv
source venv/bin/activate

# Install requirements
pip install -r requirements.txt
```

---

### 2. Run the Streamlit Dashboard (Web App)

Start the interactive web-based pricing tool:

```bash
streamlit run app.py
```

*   **Local URL:** [http://localhost:8501](http://localhost:8501)
*   **Features:** Adjust area, BHK, bathrooms, balconies, floor, parking, furnishing, transaction type, and city in the sidebar and get instant pricing reports in INR.

---

### 3. Run the FastAPI Prediction API

For headless predictions or integrating with other services, launch the FastAPI server:

```bash
uvicorn api:app --reload --port 8000
```

*   **API Root:** [http://127.0.0.1:8000/](http://127.0.0.1:8000/)
*   **Interactive Docs (Swagger):** [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
*   Detailed usage instructions can be found in the [API.md](API.md) document.

---

### 4. Build and Run with Docker

To deploy the Streamlit Dashboard as a Docker container:

```bash
# Build the Docker image
docker build -t house-price-ai .

# Run the container (maps port 8501)
docker run -p 8501:8501 house-price-ai
```

Once running, navigate to [http://localhost:8501](http://localhost:8501) in your browser.

---

## 🧠 Model & Training details

*   **Algorithm:** Random Forest Regressor
*   **Evaluation Metric:** Root Mean Squared Error (RMSE)
*   **Optimization:** Scikit-learn `GridSearchCV` hyperparameter tuning (optimized `n_estimators`, `max_depth`, `min_samples_split`, and `min_samples_leaf`)
*   **Training Script:** [main.py](main.py) loads `house_prices.csv`, engineers property features, runs grid-search, exports charts, and serializes the best estimator to `house_price_model.pkl`.

### Performance Metrics (on 30% Validation Split)
*   **R² Score (Accuracy):** 93.40%
*   **RMSE (Typical Error):** ₹26.70 Lac (INR 2,670,265)
*   **MAE (Average Error):** ₹9.40 Lac (INR 939,591)
*   **Dataset Size:** 165,603 rows

---

## 👨‍💻 Author & Professional Resume

*   **Vipin Kumar Singh**
*   *Automation & Robotics Engineering*
*   *Army Institute of Technology, Pune*
*   **GitHub:** [VipinSinghRajput70](https://github.com/VipinSinghRajput70)
*   **Professional Resume:** Read my [Professional Resume](RESUME.md) highlighting my skills, projects, and academic background.