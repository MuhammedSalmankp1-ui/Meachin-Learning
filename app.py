import pandas as pd
import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

st.title("heart Disease Prediction App")
df=pd.read_csv(r"C:\Users\user\Downloads\archive (17)\heart_disease_cleveland.csv")
st.subheader("Header preview")
st.write(df.head(10))
st.write("Rows:",df.shape[0],"Columns:",df.shape[1])

st.subheader("missing value(before fixing)")
st.write(df.isnull().sum())
df=df.fillna(df.median())

x=df.drop("target",axis=1)
y=df["target"]
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)

models={
    "Logistic Regression":LogisticRegression(max_iter=1000),
    "Random Forest":RandomForestClassifier(random_state=42),
    "KNN":KNeighborsClassifier(),
}
score={}
for name,model in models.items():
    model.fit(x_train,y_train)
    score[name]=accuracy_score(y_test,model.predict(x_test))*100

st.subheader("model comparison(accuracy%)")
st.bar_chart(pd.Series(score))
st.write(pd.Series(score).round(2))    


st.subheader("try a prediction")
model_choice = st.selectbox("Choose a model", list(models.keys()))

age=st.slider("age",29,77,54)
sex=st.selectbox("sex",[1,0],format_func=lambda v:"Male" if v==1 else"Female")
cp=st.selectbox("Chest pain type",[1,2,3,4],format_func=lambda v:{1:"typical angina",2:"atypical angina",3:"non_anginal pain",4:"asymptomatic"}[v])
trestbps = st.slider("Resting blood pressure", 94, 200, 130)
chol = st.slider("Cholesterol", 126, 564, 245)
fbs = st.selectbox("Fasting blood sugar > 120", [0, 1],format_func=lambda v: "Yes" if v == 1 else "No")
restecg = st.selectbox("Resting ECG", [0, 1, 2],format_func=lambda v: {0: "Normal", 1: "ST-T abnormality",2: "Left ventricular hypertrophy"}[v])
thalach = st.slider("Max heart rate", 71, 202, 150)
exang = st.selectbox("Exercise induced angina", [0, 1], format_func=lambda v: "Yes" if v == 1 else "No")
oldpeak = st.slider("ST depression (oldpeak)", 0.0, 6.2, 1.0)
slope = st.selectbox("Slope of ST segment", [1, 2, 3], format_func=lambda v: {1: "Upsloping", 2: "Flat", 3: "Downsloping"}[v])
ca = st.selectbox("Major vessels colored (0-3)", [0, 1, 2, 3])
thal = st.selectbox("Thalassemia", [3, 6, 7],format_func=lambda v: {3: "Normal", 6: "Fixed defect", 7: "Reversible defect"}[v])


if st.button("Prediction"):
    row=pd.DataFrame([[age,sex,cp,trestbps,chol,fbs,restecg,thalach,exang,oldpeak,slope,ca,thal]],columns=x.columns)
    result = models[model_choice].predict(row)[0]
    if result == 1:
        st.error("Prediction: Heart Disease")
    else:
        st.success("Prediction: No Heart Disease")
