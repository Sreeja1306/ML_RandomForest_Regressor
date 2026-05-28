import streamlit as st
import numpy as np
import pickle

# ------------------------------------------------
# Page Configuration
# ------------------------------------------------
st.set_page_config(
    page_title="Heart Disease Classification",
    layout="wide"
)

# ------------------------------------------------
# Load CSS
# ------------------------------------------------
with open("static/styles.css") as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# ------------------------------------------------
# Load Model & Encoders
# ------------------------------------------------
model = pickle.load(open("models/DecisionTree_Classifier.pkl", "rb"))
le_dict = pickle.load(open("models/label_encoders.pkl", "rb"))

# ------------------------------------------------
# Title
# ------------------------------------------------
st.markdown(
    "<h1 class='main-title'>Heart Disease Classification App</h1>",
    unsafe_allow_html=True
)

st.markdown(
    """
    <div class='info-box'>
    Predict whether a patient has Heart Disease or Not
    using Decision Tree Classification 
    </div>
    """,
    unsafe_allow_html=True
)

# ------------------------------------------------
# Sidebar
# ------------------------------------------------
st.sidebar.header(" Model Information")
st.sidebar.success("Algorithm : Decision Tree Classifier")
st.sidebar.success("Hyperparameter Tuning : GridSearchCV")
st.sidebar.success("Dataset : Heart Disease")

# ------------------------------------------------
# Input Dictionaries
# ------------------------------------------------
sex_dict = {"Male": "male", "Female": "female"}
chest_pain_dict = {
    "Typical Angina": "typical_angina",
    "Atypical Angina": "atypical_angina",
    "Non-Anginal Pain": "non_anginal",
    "Asymptomatic": "asymptomatic"
}
fbs_dict = {"Greater than 120 mg/dl": "> 120 mg/dl", "120 mg/dl or less": "<= 120 mg/dl"}
ecg_dict = {
    "Normal": "normal",
    "ST-T Wave Abnormality": "st_t_abnormality",
    "Left Ventricular Hypertrophy": "lv_hypertrophy"
}
angina_dict = {"Yes": "yes", "No": "no"}

# ------------------------------------------------
# User Inputs
# ------------------------------------------------
st.subheader(" Enter Patient Details")

col1, col2, col3 = st.columns(3)

with col1:
    age = st.number_input("Age", min_value=20, max_value=100, value=50)
    sex = st.selectbox("Sex", list(sex_dict.keys()))
    chest_pain = st.selectbox("Chest Pain Type", list(chest_pain_dict.keys()))

with col2:
    resting_bp = st.number_input("Resting Blood Pressure (mm Hg)", min_value=80, max_value=220, value=120)
    cholesterol = st.number_input("Cholesterol (mg/dl)", min_value=100, max_value=600, value=200)
    fbs = st.selectbox("Fasting Blood Sugar", list(fbs_dict.keys()))

with col3:
    ecg = st.selectbox("Resting ECG", list(ecg_dict.keys()))
    max_hr = st.number_input("Max Heart Rate Achieved", min_value=60, max_value=220, value=150)
    exercise_angina = st.selectbox("Exercise-Induced Angina", list(angina_dict.keys()))
    st_depression = st.slider("ST Depression", 0.0, 7.0, 1.0, step=0.1)

# ------------------------------------------------
# Prediction
# ------------------------------------------------
if st.button(" Predict Heart Disease"):

    def encode(le, val):
        return le.transform([val])[0]

    input_data = np.array([[
        age,
        encode(le_dict['sex'], sex_dict[sex]),
        encode(le_dict['chest_pain_type'], chest_pain_dict[chest_pain]),
        resting_bp,
        cholesterol,
        encode(le_dict['fasting_blood_sugar'], fbs_dict[fbs]),
        encode(le_dict['resting_ecg'], ecg_dict[ecg]),
        max_hr,
        encode(le_dict['exercise_angina'], angina_dict[exercise_angina]),
        st_depression
    ]])

    prediction = model.predict(input_data)
    probability = model.predict_proba(input_data)

    classes = le_dict['target'].classes_
    pred_label = classes[prediction[0]]

    if pred_label == "Disease":
        result = " Heart Disease Detected"
        message = " Please consult a cardiologist immediately."
        confidence = probability[0][prediction[0]] * 100
    else:
        result = " No Heart Disease"
        message = " The patient appears to be in good cardiac health."
        confidence = probability[0][prediction[0]] * 100

    st.markdown(
        f"""
        <div class='prediction-box'>
            {result}
            <br><br>
            <span>{message}</span>
            <br><br>
            Prediction Confidence : {confidence:.2f}%
        </div>
        """,
        unsafe_allow_html=True
    )

# ------------------------------------------------
# Feature Descriptions
# ------------------------------------------------
st.markdown("---")
st.subheader(" Feature Meanings")

with st.expander("Sex"):
    st.write("• Male\n• Female")

with st.expander("Chest Pain Type"):
    st.write("• Typical Angina\n• Atypical Angina\n• Non-Anginal Pain\n• Asymptomatic")

with st.expander("Fasting Blood Sugar"):
    st.write("• Greater than 120 mg/dl\n• 120 mg/dl or less")

with st.expander("Resting ECG"):
    st.write("• Normal\n• ST-T Wave Abnormality\n• Left Ventricular Hypertrophy")

with st.expander("Exercise-Induced Angina"):
    st.write("• Yes\n• No")

# ------------------------------------------------
# Footer
# ------------------------------------------------
st.markdown(
    """
    <hr>
    <center>
    <h4> Built using Streamlit, Scikit-Learn & GridSearchCV </h4>
    </center>
    """,
    unsafe_allow_html=True
)
