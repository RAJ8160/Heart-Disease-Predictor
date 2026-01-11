import streamlit as st
import pandas as pd
import joblib
import os

# ---------- Page Configuration ----------
st.set_page_config(
    page_title="Heart Disease Predictor",
    page_icon="❤️",
    layout="wide"
)

# ---------- Custom CSS for Simple Styling ----------
st.markdown("""
<style>
    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #ff6b6b 0%, #ee5a6f 100%);
    }
    
    [data-testid="stSidebar"] * {
        color: white !important;
    }
    
    /* Main content background */
    .main {
        background-color: #f5f7fa;
    }
    
    /* Card styling */
    .card {
        background: white;
        padding: 25px;
        border-radius: 15px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        margin-bottom: 20px;
    }
    
    /* Animated heart */
    @keyframes heartbeat {
        0%, 100% { transform: scale(1); }
        50% { transform: scale(1.1); }
    }
    
    .heart {
        animation: heartbeat 1.2s infinite;
        display: inline-block;
        font-size: 60px;
    }
    
    /* Headers */
    .main-title {
        color: #ff6b6b;
        font-size: 42px;
        font-weight: bold;
        text-align: center;
        margin-bottom: 10px;
    }
    
    .subtitle {
        color: #666;
        text-align: center;
        font-size: 18px;
        margin-bottom: 30px;
    }
    
    /* Info boxes */
    .info-item {
        background: #fff3f3;
        padding: 15px;
        border-radius: 10px;
        margin: 10px 0;
        border-left: 4px solid #ff6b6b;
    }
    
    .info-title {
        color: #ff6b6b;
        font-weight: bold;
        font-size: 18px;
    }
    
    /* Button */
    .stButton>button {
        background: linear-gradient(135deg, #ff6b6b 0%, #ee5a6f 100%);
        color: white;
        font-size: 18px;
        font-weight: bold;
        padding: 12px 30px;
        border-radius: 30px;
        border: none;
        width: 100%;
    }
    
    .stButton>button:hover {
        transform: scale(1.02);
        box-shadow: 0 5px 15px rgba(255, 107, 107, 0.4);
    }
    
    /* Results */
    .result-box {
        padding: 25px;
        border-radius: 15px;
        text-align: center;
        font-size: 22px;
        font-weight: bold;
        margin-top: 20px;
    }
    
    .risk-high {
        background: #ffebee;
        border: 3px solid #f44336;
        color: #c62828;
    }
    
    .risk-low {
        background: #e8f5e9;
        border: 3px solid #4caf50;
        color: #2e7d32;
    }
</style>
""", unsafe_allow_html=True)

# ---------- Load Model ----------
try:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    model = joblib.load(os.path.join(BASE_DIR, "Logistic_Regression.pkl"))
    scaler = joblib.load(os.path.join(BASE_DIR, "scaler.pkl"))
    expected_columns = joblib.load(os.path.join(BASE_DIR, "columns.pkl"))
    model_loaded = True
except:
    model_loaded = False

# ---------- Sidebar Navigation ----------
st.sidebar.markdown("<h1 style='text-align: center;'>❤️ Menu</h1>", unsafe_allow_html=True)
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigate to:",
    ["🏠 Model Info", "📝 Prediction Form"],
    index=0
)

st.sidebar.markdown("---")
st.sidebar.markdown("### About")
st.sidebar.info("This app predicts heart disease risk using machine learning.")

# ---------- PAGE 1: Model Information ----------
if page == "🏠 Model Info":
    st.markdown("<div class='main-title'>Heart Disease Prediction Model</div>", unsafe_allow_html=True)
    st.markdown("<div class='subtitle'>Learn about our AI-powered prediction system</div>", unsafe_allow_html=True)
    st.markdown("<div style='text-align: center; margin: 20px;'><span class='heart'>❤️</span></div>", unsafe_allow_html=True)
    
    # Creator Information
    st.markdown("### 👨‍💻 Creator Information")
    st.markdown("""
    <div class='info-item'>
        <div class='info-title'>Developer</div>
        <div>Raj Rabadiya</div>
    </div>
    <div class='info-item'>
        <div class='info-title'>Purpose</div>
        <div>Early detection and risk assessment of cardiovascular disease</div>
    </div>
    <div class='info-item'>
        <div class='info-title'>Version</div>
        <div>1.0.0 - Released 2026</div>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Model Details
    st.markdown("### 🤖 Model Details")
    st.markdown("""
    <div class='info-item'>
        <div class='info-title'>Algorithm</div>
        <div>Logistic_Regression</div>
    </div>
    <div class='info-item'>
        <div class='info-title'>Model Accuracy</div>
        <div>~72-75% (Update with your actual accuracy)</div>
    </div>
    <div class='info-item'>
        <div class='info-title'>Training Dataset</div>
        <div>Cardiovascular Disease dataset with 70,000+ patient records</div>
    </div>
    <div class='info-item'>
        <div class='info-title'>Prediction Threshold</div>
        <div>65% probability for positive prediction</div>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Features/Columns
    st.markdown("### 📊 Input Features")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        **Personal Information:**
        - Age (years)
        - Gender (Male/Female)
        - Height (cm)
        - Weight (kg)
        """)
        
        st.markdown("""
        **Medical Measurements:**
        - Systolic Blood Pressure
        - Diastolic Blood Pressure
        """)
    
    with col2:
        st.markdown("""
        **Lab Results:**
        - Cholesterol Level (Normal/Above/Well Above)
        - Glucose Level (Normal/Above/Well Above)
        """)
        
        st.markdown("""
        **Lifestyle Factors:**
        - Smoking Status
        - Alcohol Consumption
        - Physical Activity
        """)
    
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # How it Works
    st.markdown("### ⚙️ How It Works")
    st.markdown("""
    1. **Input Collection**: You provide your health information
    2. **Data Processing**: The app normalizes and scales your data
    3. **ML Prediction**: Random Forest algorithm analyzes patterns
    4. **Risk Assessment**: Returns probability score (0-100%)
    5. **Result Display**: Shows risk level with recommendations
    """)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Disclaimer
    st.warning("⚠️ **Disclaimer**: This is a screening tool for educational purposes. Always consult a healthcare professional for medical advice.")

# ---------- PAGE 2: Prediction Form ----------
elif page == "📝 Prediction Form":
    st.markdown("<div class='main-title'>Heart Disease Prediction</div>", unsafe_allow_html=True)
    st.markdown("<div class='subtitle'>Fill in your information to check your heart health risk</div>", unsafe_allow_html=True)
    
    if not model_loaded:
        st.error("⚠️ Model files not found. Please ensure Random_Forest.pkl, scaler.pkl, and columns.pkl are in the same folder.")
    else:
        
        with st.form("prediction_form"):
            st.markdown("#### 👤 Personal Information")
            col1, col2 = st.columns(2)
            
            with col1:
                age = st.number_input("Age (years)", min_value=1, max_value=120, value=45)
                height = st.number_input("Height (cm)", min_value=50, max_value=250, value=170)
            
            with col2:
                gender = st.selectbox("Gender", ["Male", "Female"])
                weight = st.number_input("Weight (kg)", min_value=10, max_value=300, value=70)
            
            st.markdown("---")
            st.markdown("#### 🩺 Blood Pressure")
            col3, col4 = st.columns(2)
            
            with col3:
                ap_hi = st.number_input("Systolic BP (upper number)", min_value=50, max_value=250, value=120)
            
            with col4:
                ap_lo = st.number_input("Diastolic BP (lower number)", min_value=30, max_value=150, value=80)
            
            st.markdown("---")
            st.markdown("#### 🔬 Lab Results")
            col5, col6 = st.columns(2)
            
            with col5:
                cholesterol = st.selectbox("Cholesterol Level", ["Normal", "Above Normal", "Well Above Normal"])
            
            with col6:
                glucose = st.selectbox("Glucose Level", ["Normal", "Above Normal", "Well Above Normal"])
            
            st.markdown("---")
            st.markdown("#### 🏃 Lifestyle")
            col7, col8, col9 = st.columns(3)
            
            with col7:
                smoke = st.radio("Smoking", ["No", "Yes"])
            
            with col8:
                alco = st.radio("Alcohol", ["No", "Yes"])
            
            with col9:
                active = st.radio("Exercise", ["Yes", "No"])
            
            st.markdown("<br>", unsafe_allow_html=True)
            submit = st.form_submit_button("🔍 Predict Risk")
        
        # ---------- Prediction Logic ----------
        if submit:
            with st.spinner("Analyzing your data..."):
                gender_code = 2 if gender == "Male" else 1
                chol_map = {"Normal": 1, "Above Normal": 2, "Well Above Normal": 3}
                gluc_map = {"Normal": 1, "Above Normal": 2, "Well Above Normal": 3}
                
                input_data = {
                    "age": age,
                    "gender": gender_code,
                    "height": height,
                    "weight": weight,
                    "ap_hi": ap_hi,
                    "ap_lo": ap_lo,
                    "cholesterol": chol_map[cholesterol],
                    "gluc": gluc_map[glucose],
                    "smoke": 1 if smoke == "Yes" else 0,
                    "alco": 1 if alco == "Yes" else 0,
                    "active": 1 if active == "Yes" else 0,
                }
                
                df = pd.DataFrame([input_data])
                numerical_cols = ['age','height','weight','ap_hi','ap_lo','cholesterol','gluc']
                # Align columns
                for col in expected_columns:
                    if col not in df.columns:
                        df[col] = 0
                df = df[expected_columns]
                
                df[numerical_cols] = scaler.transform(df[numerical_cols])
                prob = model.predict_proba(df)[0][1]
                
                # Display Results
                st.markdown("### 📊 Prediction Results")
                st.progress(prob)
                st.markdown(f"**Risk Probability: {prob*100:.1f}%**")
                
                if prob >= 0.55:
                    st.markdown(f"""
                    <div class='result-box risk-high'>
                        ⚠️ High Risk Detected<br>
                        <span style='font-size: 16px;'>Please consult a doctor</span>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    st.info("**Recommendation:** Schedule an appointment with a cardiologist for detailed examination.")
                else:
                    st.markdown(f"""
                    <div class='result-box risk-low'>
                        ✅ Low Risk Detected<br>
                        <span style='font-size: 16px;'>Keep up the healthy lifestyle!</span>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    st.success("**Recommendation:** Continue maintaining a healthy diet and regular exercise.")

# ---------- Footer ----------
st.markdown("---")
st.markdown("<div style='text-align: center; color: #666;'>Made with ❤️ using Streamlit | For Educational Purposes Only</div>", unsafe_allow_html=True)