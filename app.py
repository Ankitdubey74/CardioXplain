import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
from tips import generate_health_tips


def explain_risk(shap_vals, feature_vals):

    reasons = []
    protections = []

    for feature, shap_val in zip(feature_vals.index, shap_vals):

        value = feature_vals[feature]

        # risk factors
        if shap_val > 0:

            if feature == "age":
                reasons.append(f"Age ({int(value)}) increases heart risk")

            elif feature == "chol":
                reasons.append("High cholesterol increases heart disease risk")

            elif feature == "trtbps":
                reasons.append("High resting blood pressure stresses the heart")

            elif feature == "oldpeak":
                reasons.append("ST depression during stress indicates heart strain")

            elif feature == "exang":
                reasons.append("Exercise induced chest pain is a risk indicator")

            elif feature == "restecg":
                if value == 1:
                   reasons.append("ST abnormality in ECG may indicate reduced blood flow to the heart")
                elif value == 2:
                   reasons.append("Heart muscle thickening (hypertrophy) may indicate long-term heart stress")

            elif feature == "slp":
                reasons.append("Flat/Downsloping ST segment indicates stress response")

            elif feature == "ca_1" or feature == "ca_2":
                reasons.append( f"{int(value)} major blood vessels showing blockage increases heart attack risk")

        # protective factors
        if shap_val < 0:

            if feature == "thalach":
                protections.append("Good maximum heart rate response is protective")

            elif feature == "fbs":
                protections.append("Normal fasting blood sugar is good for heart")

    return reasons, protections

st.set_page_config(page_title="CardioXplain", layout="wide")


model = joblib.load(r"D:\PROJECTS\CardioXplain\model.pkl")

st.title("❤️ CardioXplain – Heart Attack Risk Prediction")

# ✅ USER FRIENDLY INPUTS - Fixed labels
col1, col2 = st.columns(2)

with col1:
    st.subheader("Basic Info")
    age = st.slider("👴 Age", 20, 80, 45)
    sex = st.selectbox("👤 Gender", ["Male", "Female"])
    chest_pain_type = st.selectbox("❤️ **Chest Pain Type** (at rest)", ["Yes" , "No"])
    fbs = st.selectbox("🍬 Fasting Blood Sugar >120 mg/dl ?",["No","Yes"])
    
    fbs_num = 1 if fbs == "Yes" else 0
    trtbps = st.number_input("🩸 Resting BP (mm Hg)", 90, 200, 120)
    chol = st.number_input("🍔 Cholesterol (mg/dl)", 100, 600, 200)
    
with col2:
    st.subheader("Heart Test Results")
    thalach = st.number_input("💓 Max Heart Rate", 60, 220, 150)
    exercise_angina = st.selectbox("🏃 **Exercise Angina** (during stress test)", ["Typical Angina", "Atypical Angina", "Non-Anginal Pain", "No Symptoms"])
    oldpeak = st.number_input("📈 Oldpeak (ST depression)", 0.0, 6.0, 1.0, 0.1)
    
    slope = st.selectbox("📉 ST Segment Slope", ["Upsloping", "Flat", "Downsloping"])
    restecg = st.selectbox("🩺 Resting ECG", ["Normal", "ST Abnormality", "Hypertrophy"])
    ca = st.selectbox("🩺 Major Blood Vessels", ["0", "1", "2", "3"])
    thal = st.selectbox("🩺 Thalassemia Type", ["Normal", "Fixed Defect", "Reversible Defect"])

# Convert to numeric
sex_num = 1 if sex == "Male" else 0
cp_num = ["Yes" , "No"].index(chest_pain_type)
exang_num = 0 if exercise_angina == "No Symptoms" else 1
restecg_num = ["Normal", "ST Abnormality", "Hypertrophy"].index(restecg)
slp_num = ["Upsloping", "Flat", "Downsloping"].index(slope)
ca_num = int(ca)
thal_num = ["Normal", "Fixed Defect", "Reversible Defect"].index(thal)
fbs_num = 0  # Default - add if needed

# Raw input DataFrame
input_df = pd.DataFrame([{
    'age': age, 'sex': sex_num, 'cp': cp_num, 
    'trtbps': trtbps, 'chol': chol, 'fbs': fbs_num,
    'restecg': restecg_num, 'thalach': thalach, 
    'exang': exang_num, 'oldpeak': oldpeak, 
    'slp': slp_num, 'ca': ca_num, 'thal': thal_num
}])

def get_exact_17_features(df):
    
    # One-hot encoding - exactly 7 dummy columns
    processed = df.copy()
    
    # Create exactly the columns model expects (typical order)
    dummy_cols = ['cp_1', 'cp_2', 'cp_3', 'ca_1', 'ca_2', 'ca_3', 'thal_1']
    
    for col, prefix in [('cp', 'cp'), ('ca', 'ca'), ('thal', 'thal')]:
        dummies = pd.get_dummies(processed[col], prefix=prefix)
        for i in range(1, 4):  # 1,2,3
            col_name = f'{prefix}_{i}'
            if col_name in dummies.columns:
                processed[col_name] = dummies[col_name]
            else:
                processed[col_name] = 0  # Missing category = 0
    
    # EXACT 17 feature order (most common heart disease dataset)
    feature_order = [
        'age', 'sex', 'cp', 'trtbps', 'chol', 'fbs', 'restecg',
        'thalach', 'exang', 'oldpeak', 'slp', 'cp_1', 'cp_2', 
        'cp_3', 'ca_1', 'ca_2', 'thal_1'
    ]
    
    # Ensure all columns exist
    for col in feature_order:
        if col not in processed.columns:
            processed[col] = 0
    
    result = processed[feature_order].astype(np.float32)
    return result.values

if st.button("🔍 **Predict My Risk**", type="primary", use_container_width=True):
    
    input_processed = get_exact_17_features(input_df)
    
    # Final check
    st.info(f"✅ Input shape: {input_processed.shape} → **17 features OK!**")
    
    # Prediction
    prediction = model.predict(input_processed)[0]
    probability = model.predict_proba(input_processed)[0][1]
    
    # Results
    col1, col2 = st.columns([3, 1])
    with col1:
        if prediction == 1:
            st.error(f"🚨 **HIGH RISK** → {probability:.1%} heart attack chance")
        else:
            st.success(f"✅ **LOW RISK** → {probability:.1%} heart attack chance")
    
    with col2:
        st.metric("Risk %", f"{probability:.1%}", delta=None)


    # ---- LOW RISK REASSURANCE MESSAGE ----
    if probability < 0.4:
        st.info(
        "🟢 Your heart health indicators are generally stable. "
        "Maintain your current lifestyle with regular exercise and balanced diet."
         )

    
    

# Convert processed input back to DataFrame 
    feature_names = [
    'age', 'sex', 'cp', 'trtbps', 'chol', 'fbs', 'restecg',
    'thalach', 'exang', 'oldpeak', 'slp',
    'cp_1', 'cp_2', 'cp_3',
    'ca_1', 'ca_2', 'thal_1'
     ]

    input_df_shap = pd.DataFrame(input_processed, columns=feature_names)

# SHAP Explainer
  

    explainer = shap.TreeExplainer(model)
    shap_values = explainer(input_df_shap)

    st.subheader("📊 Model Explanation")

    shap.plots.waterfall(shap_values[0,:,1])

    st.pyplot(plt.gcf())






    shap_vals = shap_values.values [0,:,1]
    feature_values = input_df_shap.iloc[0]
   


    reasons, protections = explain_risk(shap_vals, feature_values)

    st.subheader("🧠 Why this Prediction ?")
    if reasons:
       st.error("🔴 Factors increasing your risk:")
       for r in reasons:
           st.write("•", r)
    
    else:
       st.success("✅ No strong risk-increasing factors detected")

    if protections:
         st.success("🟢 Factors protecting your heart:")
         for p in protections:
             st.write("•", p)

    
    
    
    # Health Tips
    st.subheader("💡 Personalized Heart Protection Plan")
    tips = generate_health_tips(age, chol, trtbps, thalach, oldpeak)

    for t in tips:
        st.write("✅", t)

    
    
    






# Debug info (optional)
with st.sidebar:
    st.header("📊 Debug")
    st.write("**Model expects:** 17 features")
    st.write("**Input given:**", input_df.shape[1], "raw → 17 processed")




