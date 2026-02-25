
import streamlit as st
import joblib
import pandas as pd

heart_model = joblib.load('heart_model.joblib')
parkinsons_model = joblib.load('parkinsons_model.joblib')
parkinsons_scaler = joblib.load('parkinsons_scaler.joblib')
breast_model = joblib.load('breast_cancer_model.joblib')
heart_accuracy = joblib.load('heart_accuracy.joblib')
parkinsons_accuracy = joblib.load('parkinsons_accuracy.joblib')
breast_accuracy = joblib.load('breast_accuracy.joblib')


st.title('🩺 MULTI DISEASE PREDICTION SYSTEM 🩺')
st.sidebar.title("🧭 Navigation")
options = ["Heart Disease","Parkinsons Disease","Breast Cancer Disease"]
Disease = st.sidebar.selectbox( "Select Disease",options)

if Disease == options[0]:
    st.header("Heart Disease Prediction")
    st.success(f"Model Accuracy: {heart_accuracy*100:.2f}%")
    st.info("Enter patient details and click predict")
    st.divider()

    heart_labels = [
        'age','sex','cp','trestbps','chol','fbs',
        'restecg','thalach','exang','oldpeak','slope','ca','thal'
    ]   
    features=[]
    default_values = [52,1,0,130,250,0,1,150,0,1.2,2,0,2]
    for i, label in enumerate(heart_labels):
        value = st.number_input(label, value=float(default_values[i]), key=f"heart_{i}")
        features.append(value)

    if st.button('PREDICT HEART DISEASE'):
        if sum(features)==0:
            st.warning("⚠️Please Enter Patient Details First⚠️")
        else:
            input_df = pd.DataFrame([features], columns=heart_labels)
            prediction = heart_model.predict(input_df)
            prob = heart_model.predict_proba(input_df)
            st.write("Prediction Probability:", prob)
            if prediction[0]==1:
                st.error("⚠️ Person Has Heart Disease ⚠️")
            else:
                st.success("☑️ Person Is Healthy ☑️")


elif Disease == options[1]:
    st.header('Parkinsons Prediction')
    st.success(f"Model Accuracy: {parkinsons_accuracy*100:.2f}%")
    st.info("Enter patient details and click predict")
    st.divider()

    parkinsons_labels = [
        'MDVP:Fo(Hz)', 'MDVP:Fhi(Hz)', 'MDVP:Flo(Hz)',
        'MDVP:Jitter(%)', 'MDVP:Jitter(Abs)', 'MDVP:RAP',
        'MDVP:PPQ', 'Jitter:DDP', 'MDVP:Shimmer',
        'MDVP:Shimmer(dB)', 'Shimmer:APQ3', 'Shimmer:APQ5',
        'MDVP:APQ', 'Shimmer:DDA', 'NHR', 'HNR',
        'RPDE', 'DFA', 'spread1', 'spread2', 'D2', 'PPE'
    ]

    features=[]
    for i, label in enumerate(parkinsons_labels):
        value = st.number_input(label,value=0.0,step=0.00001,format="%.5f",key=f"park_{i}")
        features.append(value)
    if st.button("Predict Parkinsons"):
        input_df = pd.DataFrame([features], columns=parkinsons_labels)
        features_scaled = parkinsons_scaler.transform(input_df)
        prediction = parkinsons_model.predict(features_scaled)
        if prediction[0] == 1:
            st.error("⚠️ Person Has Parkinsons Disease ⚠️")
        else:
            st.success("☑️ Person Is Healthy ☑️")

elif Disease == options[2]:
    st.header('Breast Cancer Prediction')
    st.success(f"Model Accuracy: {breast_accuracy*100:.2f}%")
    st.info("Enter patient details and click predict")
    st.divider()

    breast_labels = [
        'radius_mean','texture_mean','perimeter_mean','area_mean','smoothness_mean',
        'compactness_mean','concavity_mean','concave points_mean','symmetry_mean','fractal_dimension_mean',
        'radius_se','texture_se','perimeter_se','area_se','smoothness_se',
        'compactness_se','concavity_se','concave points_se','symmetry_se','fractal_dimension_se',
        'radius_worst','texture_worst','perimeter_worst','area_worst','smoothness_worst',
        'compactness_worst','concavity_worst','concave points_worst','symmetry_worst','fractal_dimension_worst'
    ]
    features=[]
    for i, label in enumerate(breast_labels):
        value = st.number_input(label,value=0.0,key=f"breast_{i}")
        features.append(value)
    if st.button("Predict Breast Cancer"):
        input_df = pd.DataFrame([features], columns=breast_labels)
        prediction=breast_model.predict(input_df)
        if prediction[0]=='M':
            st.error("⚠️ Breast Cancer Detected⚠️")
        else:
            st.success("☑️ No Breast Cancer Detected☑️")




