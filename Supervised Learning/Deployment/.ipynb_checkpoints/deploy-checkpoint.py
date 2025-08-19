import streamlit as st
import joblib
import numpy as np
from PIL import Image

st.title("Welcome to Deployment file!")
st.header("Data Science")
st.subheader("Data Description")
st.write("Enter description here")

st.image(Image.open(r"/Users/safna/Desktop/Study Materials/DS Techolas/Machine Learning/Supervised Learning/Deployment/titanic.jpg"))

model=joblib.load('titanic.pk1')
le1=joblib.load('le1.pk1')
le2=joblib.load('le2.pk1')
scalar=joblib.load('scalar.pk1')

# User Input
pclass = st.number_input("Enter your PClass:")
options = ["male","female"]
sex = st.selectbox("Choose your Gender:",options)

age = st.number_input("Enter your Age: ")
sibsp = st.number_input("Enter your SibSp: ")
parch = st.number_input("Enter your Parch: ")

embarked_options = ['C','Q','S']
embarked = st.selectbox("Choose your Embarkation Port:",embarked_options)

if st.button("Predict"):
    if sex and embarked:
        try:
            sex = le1.transform([sex])[0]
            embarked = le2.transform([embarked])[0]

            prediction = model.predict(scalar.transform([[pclass, sex, age, sibsp, parch, embarked]]))[0]

            if prediction == 1:
                st.write("Prediction: Alive")
            else:
                st.write("Prediction: Dead")
                
        except exception as e:
            st.error(f"Error in prediction: {e}")