Predictive Failure Detection & Remaining Useful Life (RUL) Prediction System

A web-based Predictive Maintenance analytics platform designed to process industrial sensor telemetry data, detect anomalous equipment behavior, and estimate Remaining Useful Life (RUL) using Machine Learning models. The system provides an end-to-end ML workflow integrating anomaly detection, predictive analytics, experiment tracking, and real-time inference through an interactive dashboard.

This project was developed as a solution for industrial predictive maintenance and equipment health monitoring use cases commonly found in manufacturing, aerospace, and Industrial IoT environments.

Dashboard link:

http://localhost:8501
Problem Statement

Modern industrial systems generate massive amounts of sensor telemetry data from machines, turbines, engines, and manufacturing equipment. Traditional reactive maintenance strategies often lead to:

Unexpected equipment failures
Increased operational downtime
High maintenance costs
Reduced equipment reliability

The objective of this project is to build a centralized Predictive Maintenance system capable of:

Detecting abnormal operational behavior
Monitoring equipment health
Predicting Remaining Useful Life (RUL)
Providing real-time inference through an interactive dashboard

using industrial time-series telemetry data.

Features
Interactive Predictive Maintenance dashboard
Remaining Useful Life (RUL) prediction
Isolation Forest–based anomaly detection
Time-series feature engineering
Rolling-window statistical analysis
MLflow experiment tracking
Real-time CSV upload inference
Deployment-ready modular architecture
Saved model persistence using Joblib
Industrial telemetry analytics workflow
Intelligence / Data Sources Modeled
Industrial Sensor Telemetry
Engine Operational Cycles
Multivariate Time-Series Signals
Simulated Industrial IoT Streams
Dataset Used

Dataset:
NASA CMAPSS Turbofan Engine Degradation Dataset

Dataset File:

train_FD001.txt

The dataset contains:

Engine Unit IDs
Time Cycles
Operational Settings
Sensor Readings
Equipment Degradation Signals

Each row represents telemetry readings from an engine at a specific operational cycle.

Tech Stack
Programming Language
Python
Machine Learning & Analytics
Scikit-learn
XGBoost
Pandas
NumPy
MLflow
Visualization & Deployment
Streamlit
Matplotlib
Model Persistence
Joblib
Project Structure
Predictive-Maintenance-ML/
│
├── app/
│   └── app.py
│
├── data/
│   ├── raw/
│   │   └── train_FD001.txt
│   └── processed/
│
├── models/
│   └── xgboost_rul_model.pkl
│
├── notebooks/
│
├── src/
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── anomaly_detection.py
│   └── rul_model.py
│
├── train.py
├── test_dataset.py
├── create_sample_csv.py
├── requirements.txt
└── README.md
Machine Learning Pipeline
Data Preprocessing
Loaded NASA telemetry dataset
Assigned sensor and operational setting columns
Structured industrial telemetry records
Remaining Useful Life (RUL) Calculation

RUL=Maximum Cycle−Current Cycle

Feature Engineering

Generated rolling-window time-series features:

Rolling Mean
Rolling Standard Deviation

These features help capture:

Sensor degradation trends
Signal instability
Abnormal operating conditions
Anomaly Detection

Implemented Isolation Forest for detecting abnormal sensor behavior.

Output:

1 → Normal
-1 → Anomaly
RUL Prediction

Implemented XGBoost Regression for Remaining Useful Life estimation.

Model Metrics:

MAE ≈ 28
R² Score ≈ 0.65
Experiment Tracking

Integrated MLflow for:

parameter logging
metric tracking
experiment management
Interactive Dashboard

Built a Streamlit dashboard enabling:

CSV upload
Real-time RUL prediction
Live inference visualization
Installation & Run Locally
1. Clone Repository
git clone https://github.com/RaviSingh48/Predictive-Maintenance-ML.git

cd Predictive-Maintenance-ML
2. Create Virtual Environment
Windows
python -m venv venv

Activate environment:

.\venv\Scripts\Activate.ps1
3. Install Dependencies
pip install -r requirements.txt
Running the Project
Train the Model
python train.py
Run MLflow
mlflow ui

Open:

http://127.0.0.1:5000
Run Streamlit Dashboard
streamlit run app/app.py

Open:

http://localhost:8501
Dashboard Modules
CSV Upload Panel
Upload industrial telemetry CSV files
View uploaded sensor records
Predictive Analytics
Remaining Useful Life estimation
Real-time ML inference
Feature Engineering Pipeline
Rolling statistical feature generation
Sensor trend extraction
Model Inference
XGBoost prediction pipeline
Deployment-ready scoring workflow
Sample Workflow
Train XGBoost model using NASA telemetry data
Save trained model using Joblib
Launch Streamlit dashboard
Upload sensor CSV file
Generate RUL predictions
Analyze equipment degradation trends
Results
Model Performance
Metric	Value
MAE	~28
MSE	~1596
R² Score	~0.65
Skills Demonstrated
Machine Learning
Predictive Maintenance
Time-Series Analysis
Anomaly Detection
Feature Engineering
XGBoost Regression
Isolation Forest
MLflow
MLOps Fundamentals
Streamlit Deployment
Industrial IoT Analytics
Model Serialization
Real-Time Inference Pipelines
Future Enhancements
LSTM-based sequence modeling
Real-time sensor streaming
FastAPI deployment
Docker containerization
Cloud deployment support
Advanced dashboard visualizations
Engine health scoring
Predictive failure alerts