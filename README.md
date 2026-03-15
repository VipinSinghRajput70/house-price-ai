# 🏠 AI House Price Prediction System

This project is a **Machine Learning powered house price prediction system** built with:

- Scikit-learn
- Streamlit
- FastAPI
- Docker

The system predicts house prices based on property features and provides explainable predictions using SHAP.

---

# 🚀 Features

• Machine Learning Model Training  
• Feature Engineering  
• Hyperparameter Tuning  
• Explainable AI using SHAP  
• Streamlit Web Dashboard  
• FastAPI Prediction API  
• Docker Container Deployment  

---

# 📊 Model Features

The model uses these features:

- Living Area
- Bedrooms
- Bathrooms
- Garage Capacity
- House Age
- Location Score

---

# 🧠 Model

Algorithm used:
Random Forest Regressor



Evaluation Metric:
RMSE (Root Mean Squared Error)


---

# ⚡ Run API
uvicorn api:app --reload


Open API docs:
(http://127.0.0.1:8000/docs)



---

# 🐳 Run with Docker

Build container
docker build -t house-price-ai .


Run container
docker run -p 8501:8501 house-price-ai


Open:
(http://localhost:8501)


---

# 📂 Project Structure
advance_house_price
│
├── main.py # model training
├── app.py # Streamlit web app
├── api.py # FastAPI prediction API
├── Dockerfile # container deployment
├── requirements.txt
├── train.csv
└── house_price_model.pkl


---

# 📌 Future Improvements

• Add real location dataset  
• Deploy on AWS / GCP  
• Add CI/CD pipeline  
• Add model monitoring  

---

# 👨‍💻 Author

Vipin Kumar Singh  
Automation & Robotics Engineering  
Army Institute of Technology Pune