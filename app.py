import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder

st.set_page_config(page_title="Car Price Predictor", layout="wide")
@st.cache_resource
def train_model():
    df = pd.read_csv('car_price_prediction_.csv')
    df = df.drop(columns=['Car ID'])
    df['Age'] = 2024 - df['Year']
    
    categorical_cols = ['Brand', 'Fuel Type', 'Transmission', 'Condition', 'Model']
    encoders = {}
    df_encoded = df.copy()
    
    for col in categorical_cols:
        le = LabelEncoder()
        df_encoded[col] = le.fit_transform(df[col])
        encoders[col] = le
    
    X = df_encoded.drop(['Price', 'Year'], axis=1)
    y = df_encoded['Price']
    
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X, y)
    
    return model, encoders, df, X.columns

model, encoders, original_df, feature_cols = train_model()

st.sidebar.markdown("<h1 style='font-size: 28px; margin-bottom: 0px;'>Vrushank Tipnis</h1>", unsafe_allow_html=True)
st.sidebar.markdown("<p style='font-style: italic; color: gray;'>Data Science Project</p>", unsafe_allow_html=True)
st.sidebar.markdown("---") 

st.sidebar.header("Car Specifications")

brand = st.sidebar.selectbox("Brand", sorted(original_df['Brand'].unique()))
models_available = sorted(original_df[original_df['Brand'] == brand]['Model'].unique())
car_model = st.sidebar.selectbox("Model", models_available)

year = st.sidebar.slider("Manufacturing Year", 2000, 2024, 2018)
engine_size = st.sidebar.number_input("Engine Size (L)", 1.0, 6.0, 2.0, 0.1)
fuel = st.sidebar.selectbox("Fuel Type", original_df['Fuel Type'].unique())
trans = st.sidebar.selectbox("Transmission", original_df['Transmission'].unique())
mileage = st.sidebar.number_input("Mileage (km)", 0, 300000, 50000)
condition = st.sidebar.selectbox("Condition", original_df['Condition'].unique())

st.title("Used Car Price Prediction Dashboard")
st.markdown("This dashboard uses Machine Learning to estimate car value based on market data.")

age = 2024 - year
input_data = pd.DataFrame([[
    encoders['Brand'].transform([brand])[0],
    engine_size,
    encoders['Fuel Type'].transform([fuel])[0],
    encoders['Transmission'].transform([trans])[0],
    mileage,
    encoders['Condition'].transform([condition])[0],
    encoders['Model'].transform([car_model])[0],
    age
]], columns=feature_cols)

prediction = model.predict(input_data)[0]
st.subheader("Estimated Market Value")
st.success(f"### ${prediction:,.2f}")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Key Price Drivers")
    importances = pd.Series(model.feature_importances_, index=feature_cols).sort_values()
    fig, ax = plt.subplots()
    importances.plot(kind='barh', ax=ax, color='teal')
    plt.title("Importance of Each Feature")
    st.pyplot(fig)

with col2:
    st.subheader("Market Insights")
    avg_price = original_df[original_df['Brand'] == brand]['Price'].mean()
    st.write(f"**Brand Context:** The average price for a **{brand}** in our data is **${avg_price:,.2f}**.")
    
    if mileage > 100000:
        st.warning("High mileage is significantly impacting this car's resale value.")
    else:
        st.info("Low mileage is helping maintain a premium price point.")
    
    st.write("**Strategy:** For dealers, cars in 'New' condition with engine sizes above 3.0L show the highest profit margins.")

if st.checkbox("Show Raw Data"):
    st.write(original_df.head(50))