# 📊 Invoice Intelligence System

An end-to-end machine learning system designed to analyze vendor invoices, detect potentially risky invoices, and predict freight costs using historical purchase data.

The project integrates SQLite data processing, machine learning models, and a Streamlit dashboard to deliver real-time invoice analytics.

**🚀 Project Overview**

Organizations process thousands of invoices daily, making manual verification inefficient and error-prone. This project builds an **Invoice intelligence system** capable of:

🔍 Detecting anomalous or risky invoices
🚚 Predicting freight costs
📊 Visualizing results through an interactive dashboard

The system combines machine learning, data engineering, and interactive visualization into a unified analytics platform.

**🧠 Key Features**

✔ Freight Cost Prediction
Predicts expected freight cost based on invoice and purchase data using regression models.

✔ Invoice Risk Detection
Flags invoices with suspicious financial discrepancies using classification models.

✔ Interactive Dashboard
A modern Streamlit UI that allows users to enter invoice details and receive instant predictions.

✔ Automated ML Pipeline
Complete pipeline including:

Data extraction from SQLite

Feature engineering

Model training

Evaluation

Model persistence

✔ Modular Code Architecture
Separate modules for:

Data preprocessing

Model training

Inference

Dashboard deployment

**🏗️ Project Architecture**
Invoice Intelligence System
│
├── data
│   └── inventory.db
│
├── models
│   ├── freight_model.pkl
│   ├── freight_scaler.pkl
│   ├── invoice_flag_model.pkl
│   └── invoice_scaler.pkl
│
├── Freight_cost_prediction
│   ├── data_preprocessing.py
│   ├── modeling.py
│   ├── train.py
│   └── predict.py
│
├── invoice_flagging
│   ├── data_preprocessing.py
│   ├── modelling_evaluation.py
│   └── train.py
│
├── app.py
│
├── notebooks
│   ├── Invoice Flagging.ipynb
│   └── Predicting Freight Cost.ipynb
│
├── requirements.txt
└── README.md

**⚙️ Tech Stack**

Category- Tools
Programming- Python
Data Processing- Pandas, NumPy
Database- SQLite
Machine Learning- Scikit-learn
Models- Random Forest, Linear Regression, Decision Tree
Visualization- Streamlit
Model Persistence- Joblib

**📈 Machine Learning Models**
Freight Cost Prediction (Regression)

Models evaluated:

Linear Regression

Decision Tree Regressor
Random Forest Regressor
Best Model: Random Forest Regressor

Invoice Risk Detection (Classification)

Model used:
Random Forest Classifier


**📊 Dashboard Preview**

The Streamlit dashboard provides:

📥 Interactive invoice input panel

🚚 Freight cost prediction

⚠️ Risk detection alerts

📋 Invoice summary table

**Run the dashboard:**

streamlit run app.py

**🧪 Model Training**
Train Freight Prediction Model:
cd Freight_cost_prediction
python train.py

Train Invoice Risk Model:
cd invoice_flagging
python train.py

**🖥️ Run the Dashboard**

From the project root:

streamlit run app.py

The dashboard will launch at:

http://localhost:8501


**📦 Installation**

Clone the repository:

git clone https://github.com/your-username/invoice-intelligence-system.git
cd invoice-intelligence-system

Create a virtual environment:

python -m venv venv

Activate environment:

Windows

venv\Scripts\activate

Install dependencies:

pip install -r requirements.txt

**📊 Dataset**

The dataset is stored in a SQLite database (inventory.db) containing:

Vendor invoices

Purchase order details

Item quantities

Financial transaction values

Data is extracted and processed using SQL queries integrated with Pandas.

**🔮 Future Improvements**

Potential enhancements include:

📊 Advanced invoice analytics dashboards

📈 Fraud probability scoring

📉 Anomaly detection using Isolation Forest

☁️ Cloud deployment

📤 Batch invoice processing via CSV upload

🔍 Model explainability using SHAP

**👩‍💻 Author**

Sneha Trivedi
