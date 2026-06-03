
import streamlit as st
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier

# ඇප් එක ලස්සන කරන්න Page Configuration දානවා
st.set_page_config(page_title="Iris Predictor", page_icon="🌸", layout="centered")

st.title("🌸 Iris Flower Classification App")
st.write("මෙම ඇප් එක මගින් මලේ මිනුම් අනුව එය කුමන වර්ගයේ මලක්දැයි හඳුනාගත හැක.")

# User ගෙන් Data ගන්න Slider හදනවා
st.sidebar.header("මලේ මිනුම් ඇතුලත් කරන්න:")
sepal_length = st.sidebar.slider("Sepal Length", 4.0, 8.0, 5.4)
sepal_width = st.sidebar.slider("Sepal Width", 2.0, 4.5, 3.4)
petal_length = st.sidebar.slider("Petal Length", 1.0, 7.0, 1.3)
petal_width = st.sidebar.slider("Petal Width", 0.1, 2.5, 0.2)

# සරල AI Model එකක් Background එකේ රන් කරනවා
iris = load_iris()
X = iris.data
Y = iris.target

model = RandomForestClassifier()
model.fit(X, Y)

# User දීපු Data Predict කරනවා
prediction = model.predict([[sepal_length, sepal_width, petal_length, petal_width]])
predicted_flower = iris.target_names[prediction[0]]

# ප්‍රතිඵලය ලස්සනට Screen එකේ පෙන්වනවා
st.subheader("ප්‍රතිඵලය:")
st.success(f"මෙය බොහෝ දුරට **{predicted_flower.upper()}** වර්ගයේ මලකි!")
