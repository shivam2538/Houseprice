import os
import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

st.set_page_config(page_title="House Price Predictor", page_icon="🏠", layout="centered")
st.title("House Price Predictor")
st.write("This app trains a simple linear regression model on `Housing.csv` and predicts house prices from user inputs.")

DATA_PATH = "Housing.csv"

@st.cache_data
def load_data(path):
    return pd.read_csv(path)

@st.cache_data
def train_model(df):
    df = pd.get_dummies(df, drop_first=True)
    X = df[["area", "bedrooms", "bathrooms", "stories", "parking"]]
    y = df["price"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    return model, mse, r2

if not os.path.exists(DATA_PATH):
    st.error(f"Could not find `{DATA_PATH}` in the app folder. Please add the dataset file and refresh this page.")
    st.stop()

try:
    df = load_data(DATA_PATH)
except Exception as exc:
    st.error(f"Failed to load `{DATA_PATH}`: {exc}")
    st.stop()

if st.checkbox("Show raw data"):
    st.write(df.head())

model, mse, r2 = train_model(df)

st.subheader("Model performance")
st.write(f"Mean squared error (MSE): **{mse:.2f}**")
st.write(f"R² score: **{r2:.3f}**")

st.sidebar.header("Enter house features")
area = st.sidebar.number_input("Area", min_value=0.0, value=1000.0, step=100.0)
bedrooms = st.sidebar.number_input("Bedrooms", min_value=0, value=3, step=1)
bathrooms = st.sidebar.number_input("Bathrooms", min_value=0, value=2, step=1)
stories = st.sidebar.number_input("Stories", min_value=0, value=1, step=1)
parking = st.sidebar.number_input("Parking", min_value=0, value=1, step=1)

input_data = pd.DataFrame(
    [[area, bedrooms, bathrooms, stories, parking]],
    columns=["area", "bedrooms", "bathrooms", "stories", "parking"],
)

if st.button("Predict price"):
    prediction = model.predict(input_data)
    st.success(f"🏷️ Predicted house price: **{prediction[0]:,.2f}**")
    st.write("Input features:")
    st.write(input_data)
