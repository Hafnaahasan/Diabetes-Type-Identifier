import streamlit as st
import joblib

# Load model
model = joblib.load("model.pkl")

# Page config
st.set_page_config(page_title="Diabetes Predictor", layout="centered")

# Title
st.markdown("<h1 style='text-align: center; color: #4CAF50;'>Diabetes Prediction System</h1>", unsafe_allow_html=True)

st.write("Enter patient details below:")

# Input layout
col1, col2 = st.columns(2)

with col1:
    preg = st.number_input("Pregnancies", 0, 20)
    glucose = st.number_input("Glucose", 0, 200)
    bp = st.number_input("Blood Pressure", 0, 150)
    skin = st.number_input("Skin Thickness", 0, 100)

with col2:
    insulin = st.number_input("Insulin", 0, 900)
    bmi = st.number_input("BMI", 0.0, 70.0)
    dpf = st.number_input("Diabetes Pedigree Function", 0.0, 2.5)
    age = st.number_input("Age", 0, 120)

# Prediction
if st.button("🔍 Predict"):
    input_data = [preg, glucose, bp, skin, insulin, bmi, dpf, age]
    prediction = model.predict([input_data])

    if prediction[0] == 1:
        st.error("⚠️ High Risk of Diabetes")
    else:
        st.success("✅ Low Risk of Diabetes")


# 👇 ADD GRAPH CODE HERE (outside button)
import matplotlib.pyplot as plt

if st.checkbox("Show Input Summary"):
    values = [preg, glucose, bp, skin, insulin, bmi, dpf, age]
    labels = ["Preg", "Glu", "BP", "Skin", "Ins", "BMI", "DPF", "Age"]

    plt.figure()
    plt.bar(labels, values)
    st.pyplot(plt)