# ❤️ Heart Disease Prediction App using Streamlit

An **AI-powered Heart Disease Risk Prediction Web Application** built with **Streamlit** and **Machine Learning**.  
This application predicts the probability of heart disease based on medical and lifestyle data.

> ⚠️ This project is for **educational and screening purposes only** and does **not** replace professional medical advice.

---

## 🚀 Project Overview

Heart disease is one of the leading causes of death worldwide.  
This project helps users **analyze their heart health risk** using a trained Machine Learning model and an interactive web interface.

### Key Highlights
- 🧠 Machine Learning–based prediction
- 📊 Probability score instead of just Yes/No
- 🎨 Modern UI with animations and custom CSS
- 🧪 User-friendly medical form
- ❤️ Built using Streamlit

---

## 🖥️ Tech Stack

| Layer | Technology |
|-----|-----------|
| Frontend | Streamlit |
| Backend | Python |
| ML Algorithm | Logistic Regression |
| Data Processing | Pandas |
| Model Serialization | Joblib |
| Styling | Custom CSS |
| ML Library | scikit-learn |

---

## 📂 Project Structure
Heart-Disease-Predictor/
│
├── app.py # Main Streamlit app
├── Logistic_Regression.pkl # Trained ML model
├── scaler.pkl # StandardScaler object
├── columns.pkl # Expected feature columns
├── requirements.txt # Project dependencies
└── README.md # Project documentation


---

## 🤖 Machine Learning Model

- **Algorithm:** Logistic Regression  
- **Dataset:** Cardiovascular Disease Dataset  
- **Total Records:** 70,000+  
- **Accuracy:** ~72–75%  
- **Prediction Threshold:** 55%  

The model outputs a **probability score (0–100%)** representing heart disease risk.

---

## 📊 Input Features

### 👤 Personal Information
- Age (years)
- Gender (Male / Female)
- Height (cm)
- Weight (kg)

### 🩺 Blood Pressure
- Systolic Blood Pressure
- Diastolic Blood Pressure

### 🔬 Lab Results
- Cholesterol Level  
  - Normal  
  - Above Normal  
  - Well Above Normal
- Glucose Level  
  - Normal  
  - Above Normal  
  - Well Above Normal

### 🏃 Lifestyle Factors
- Smoking (Yes / No)
- Alcohol Consumption (Yes / No)
- Physical Activity (Yes / No)

---

## ⚙️ How the System Works

1. User enters health and lifestyle details
2. Input data is cleaned and scaled
3. Data is aligned with trained model features
4. ML model predicts risk probability
5. Result is shown with visual feedback
6. Health recommendation is displayed

---

## 🧪 Prediction Logic

```python
prob = model.predict_proba(df)[0][1]

if prob >= 0.55:
    High Risk
else:
    Low Risk


