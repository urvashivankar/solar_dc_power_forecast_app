import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error
import joblib

# Load your dataset
# For demo: using synthetic dataset
df = pd.DataFrame({
    "temperature": np.random.uniform(15, 40, 200),
    "irradiance": np.random.uniform(0, 1000, 200),
    "humidity": np.random.uniform(20, 90, 200),
    "wind_speed": np.random.uniform(0, 10, 200),
})

# Physics-inspired relationship for synthetic solar power
df["power"] = (
    df["irradiance"] * 0.9 - (df["temperature"] - 25) * 2 - df["wind_speed"] * 1.5
) / 100
df["power"] = df["power"].clip(lower=0)  # No negative values

X = df[["temperature", "irradiance", "humidity", "wind_speed"]]
y = df["power"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestRegressor(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("R²:", r2_score(y_test, y_pred))
print("RMSE:", mean_squared_error(y_test, y_pred, squared=False))

# Save trained model
joblib.dump(model, "model.pkl")
print("✅ Model saved as model.pkl")
