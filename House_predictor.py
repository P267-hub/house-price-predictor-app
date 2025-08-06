import streamlit as st
import joblib
import numpy as np
import pandas as pd

# Load trained model
model = joblib.load("house_price_model.pkl")

# App title and header
st.set_page_config(page_title="House Price Predictor", page_icon="🏠", layout="centered")
st.title("🏠 House Price Prediction App")
st.subheader("Estimate house prices using machine learning")

# Sidebar
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/619/619034.png", width=100)
    st.markdown("## Navigation")
    selected = st.radio("Go to:", ["🏡 Home", "📈 Training Data", "ℹ️ About"])

# --- Home Section ---
if selected == "🏡 Home":
    st.markdown("### 📏 Enter House Details")

    sqft = st.number_input("Enter house size (in square feet):", min_value=100, max_value=10000, step=50)

    if st.button("Predict Price"):
        input_data = np.array([[sqft]])
        prediction = model.predict(input_data)[0]
        st.success(f"💰 Estimated House Price: ₹{prediction:,.2f}")

    st.markdown("---")
    st.markdown("### 🔍 Model Details")
    st.code(f"Slope (₹/sq.ft): {model.coef_[0]:,.2f}")
    st.code(f"Intercept: {model.intercept_:,.2f}")
    st.markdown("This is a simple linear regression model trained on sample data.")

# --- Data Table Section ---
elif selected == "📈 Training Data":
    st.markdown("### 📊 Sample Training Dataset")
    X = [1000, 1500, 2000, 2500, 3000]
    y = [300000, 450000, 600000, 750000, 900000]
    df = pd.DataFrame({"Size (sq.ft)": X, "Price (₹)": y})
    st.dataframe(df)

    st.markdown("The model was trained on this simple linear relationship:")
    st.latex("Price = m \\times Area + c")

# --- About Section ---
elif selected == "ℹ️ About":
    st.markdown("### 🧠 About the Project")
    st.write("""
    This web application predicts the price of a house based on its size using a Linear Regression model.
    It's built using:
    - Python
    - Scikit-learn (for ML)
    - Streamlit (for frontend)
    """)

    st.markdown("### 📬 Contact")
    st.markdown("- 📧 Email: parthmathur2411@gmail.com")
    st.markdown("- 🌐 GitHub: [your-username](https://github.com/P267-hub)")
    st.markdown("- 🧠 Created by Parth Mathur")

