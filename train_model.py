import numpy as np
from sklearn.linear_model import LinearRegression
import joblib

X = np.array([[1000], [1500], [2000], [2500], [3000]])
y = np.array([300000, 450000, 600000, 750000, 900000])

house_model = LinearRegression()
house_model.fit(X, y)

print("Model trained successfully!")
print(f"Slope: {house_model.coef_[0]}")
print(f"Intercept: {house_model.intercept_}")

joblib.dump(house_model, "house_price_model.pkl")
print("✅ Model saved as 'house_price_model.pkl'")
