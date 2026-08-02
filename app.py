#gender-> 1 female 0 male
#churn_.1 yes 0No
#scaler is exported as scaler.plk
#model is exported as model.plk
#order of x->age,gender,tenure,monthlycharges
import streamlit as st
import joblib
import numpy as np

scaler=joblib.load("scaler.plk")
model=joblib.load("model.plk")

st.title("Churn Prediction APP")
st.divider()
st.write("plese enter the values and hit the predict button for getting a prediction")
st.divider()
age=st.number_input("Enter age",min_value=10,max_value=100,value=30)


# if gender:
#     gender_selected=1 if gender=="Female"
tenure=st.number_input("Enter Tuneure",min_value=0, max_value=130, value=10)
monthlycharge=st.number_input("enter monthly charges",min_value=30,max_value=130)
gender=st.selectbox("select the gender",["Male","Female"])
st.divider()
predictbutton=st.button("predict")
if predictbutton:
    gender_slected=1 if gender=="Female" else 0
    X=[age,gender_slected, tenure, monthlycharge]
    X1=np.array(X)
    X_array=scaler.transform([X1])
    prediction=model.predict(X_array)
    predicted="Yes" if prediction==1 else "No"
    st.write(f"the prediction is {predicted}")


else:
    st.write("plese enter the value and hit the predict button")
