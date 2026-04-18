# 🚗 Car Price Prediction Analysis

**Developer:** Vrushank Tipnis  
**Domain:** Data Science / Machine Learning  
**Goal:** Predictive Modeling & Market Analysis

---

## 📌 Project Overview
This project focuses on building a robust regression-based machine learning model to estimate the market value of used cars. By analyzing historical data and technical specifications, the model provides accurate pricing estimates to help buyers and sellers navigate the secondary car market.

## 🎯 Expected Outcomes
1. **Accurate Prediction:** Develop a machine learning model to predict car prices based on features like mileage, age, and brand.
2. **Feature Importance:** Identify which factors (e.g., Engine Size vs. Year) have the most significant impact on a car's price.
3. **Actionable Insights:** Provide data-driven advice for pricing strategies (e.g., the cost of high mileage).
4. **User Interface:** A functional Streamlit dashboard for real-time price estimation.

## 📊 Dataset Specifications
The dataset used (`car_price_prediction_.csv`) includes several key features:
- **Car Specs:** Brand, Model, Engine Size, Fuel Type, and Transmission.
- **Car History:** Manufacturing Year and Mileage (km).
- **Target Variable:** Price (Actual market value).

## 🛠️ Methodology & Technical Steps

### 1. Feature Engineering
- Created an **Age** column (Current Year - Year) to better represent depreciation.
- Handled categorical data using **Label Encoding** for the Brand, Model, and Condition columns.

### 2. Statistical Outlier Detection
- Applied statistical thresholds (IQR/Z-Score concepts) to identify and handle anomalies, ensuring that extreme data points (like a $500 Ferrari) do not skew the model's accuracy.

### 3. Machine Learning Pipeline
- **Algorithm:** Random Forest Regressor.
- **Why Random Forest?** It captures non-linear relationships (e.g., the way a car's value drops sharply in the first 3 years but stabilizes later) much better than simple linear models.
- **Hyperparameter Tuning:** Optimized the number of decision trees to balance accuracy and processing speed.

## 🚀 Interactive Dashboard
I developed a user-friendly dashboard using **Streamlit**. It allows users to:
- Input custom car details via an interactive sidebar.
- Get an instant price prediction.
- View a dynamic chart of "Key Price Drivers."

### How to Run the App:
1. Install dependencies: `pip install streamlit pandas scikit-learn matplotlib seaborn`
2. Run command: `python -m streamlit run app.py`

## 📈 Key Insights
- **Mileage Impact:** For every 10,000km added, the model predicts a specific percentage drop in value, varying by brand.
- **Brand Equity:** High-end brands like Tesla and BMW show a different depreciation curve compared to budget-friendly models.
- **Engine Size:** Larger engines generally command a premium, but only when paired with "New" or "Like New" conditions.

---
*Created by Vrushank Tipnis as part of a Data Science Portfolio.*
