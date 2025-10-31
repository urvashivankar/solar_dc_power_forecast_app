import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import requests

# Load trained model
model = joblib.load("model.pkl")

st.set_page_config(page_title="☀️ Solar DC Power Forecasting", layout="centered")

st.title("🔆 Solar DC Power Forecasting App")
st.write("Predict solar DC power output using weather conditions.")

# Sidebar navigation
menu = st.sidebar.radio("Select Option", ["Single Prediction", "Daily Curve", "Fetch Weather API"])

# --- Single Prediction ---
if menu == "Single Prediction":
    st.subheader("🌤️ Predict for one condition")

    temp = st.number_input("Temperature (°C)", 0, 50, 30)
    irr = st.number_input("Irradiance (W/m²)", 0, 1200, 800)
    hum = st.number_input("Humidity (%)", 0, 100, 50)
    wind = st.number_input("Wind Speed (m/s)", 0, 20, 3)

    if st.button("Predict Power"):
        X = pd.DataFrame([[temp, irr, hum, wind]], columns=["temperature","irradiance","humidity","wind_speed"])
        pred = model.predict(X)[0]
        st.success(f"⚡ Predicted Power: {pred:.2f} kW")

# --- Daily Curve (Manual) ---
elif menu == "Daily Curve":
    st.subheader("📈 Predict daily solar power curve")
    temp = st.slider("Avg Temperature (°C)", 0, 50, 30)
    hum = st.slider("Avg Humidity (%)", 0, 100, 50)
    wind = st.slider("Avg Wind Speed (m/s)", 0, 20, 3)

    # Synthetic irradiance profile for the day
    hours = np.arange(6, 19)  # 6 AM to 6 PM
    irradiance = [max(0, 1000 * np.sin((h-6)/12*np.pi)) for h in hours]

    df = pd.DataFrame({
        "temperature": [temp]*len(hours),
        "irradiance": irradiance,
        "humidity": [hum]*len(hours),
        "wind_speed": [wind]*len(hours),
    })

    preds = model.predict(df)

    fig, ax = plt.subplots()
    ax.plot(hours, preds, marker="o")
    ax.set_xlabel("Hour of Day")
    ax.set_ylabel("Predicted Power (kW)")
    ax.set_title("Solar Power Curve")
    st.pyplot(fig)

    st.success(f"🔋 Total Energy: {preds.sum():.2f} kWh")

# --- Fetch Weather API ---
elif menu == "Fetch Weather API":
    st.subheader("🌍 Predict using live weather data")
    api_key = st.text_input("Enter your OpenWeather API key")
    city = st.text_input("City Name", "Ahmedabad")

    if st.button("Fetch & Predict"):
        if api_key:
            url = f"http://api.openweathermap.org/data/2.5/forecast?q={city}&appid={api_key}&units=metric"
            resp = requests.get(url)
            if resp.status_code == 200:
                data = resp.json()
                temps, hums, winds, times, preds = [], [], [], [], []

                for entry in data["list"][:12]:  # Next 12 time slots
                    temp = entry["main"]["temp"]
                    hum = entry["main"]["humidity"]
                    wind = entry["wind"]["speed"]
                    irr = max(0, 1000*np.sin((pd.to_datetime(entry["dt_txt"]).hour-6)/12*np.pi))

                    X = pd.DataFrame([[temp, irr, hum, wind]], columns=["temperature","irradiance","humidity","wind_speed"])
                    pred = model.predict(X)[0]

                    temps.append(temp)
                    hums.append(hum)
                    winds.append(wind)
                    times.append(entry["dt_txt"])
                    preds.append(pred)

                df = pd.DataFrame({"time": times, "pred_power": preds})
                st.write(df)

                fig, ax = plt.subplots()
                ax.plot(df["time"], df["pred_power"], marker="o")
                ax.set_xticklabels(df["time"], rotation=45)
                ax.set_ylabel("Predicted Power (kW)")
                ax.set_title("Forecasted Power (using OpenWeather)")
                st.pyplot(fig)
            else:
                st.error("❌ Failed to fetch weather data. Check API key & city name.")
        else:
            st.warning("Please enter API key.")
