
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest

# WeatherLens Machine Learning Project

# 1. Create sample weather data
weather_data = {
    "City": [
        "Chennai", "Chennai", "Chennai", "Chennai",
        "Chennai", "Chennai", "Chennai", "Chennai",
        "Chennai", "Chennai", "Chennai", "Chennai",
        "Chennai", "Chennai", "Chennai"
    ],

    "Temperature": [
        30, 31, 32, 31, 30,
        32, 33, 31, 30, 32,
        31, 33, 45, 29, 32
    ],

    "Humidity": [
        65, 67, 64, 66, 68,
        65, 63, 67, 66, 64,
        68, 65, 25, 70, 66
    ],

    "Rainfall": [
        5, 6, 4, 7, 5,
        6, 4, 5, 7, 6,
        5, 4, 0, 8, 5
    ]
}

# 2. Convert data into a DataFrame
df = pd.DataFrame(weather_data)

print("\nWEATHER RECORDS")
print(df)

# 3. Select features for machine learning
features = df[[
    "Temperature",
    "Humidity",
    "Rainfall"
]]

# 4. Create the Isolation Forest model
model = IsolationForest(
    contamination=0.15,
    random_state=42
)

# 5. Detect unusual weather records
df["Anomaly"] = model.fit_predict(features)

# -1 means unusual
#  1 means normal

df["Weather Status"] = np.where(
    df["Anomaly"] == -1,
    "Unusual",
    "Normal"
)

# 6. Display machine learning results
print("\nMACHINE LEARNING RESULTS")
print(df[[
    "Temperature",
    "Humidity",
    "Rainfall",
    "Weather Status"
]])

# 7. Display unusual weather records
unusual_records = df[df["Anomaly"] == -1]

print("\nUNUSUAL WEATHER RECORDS")
print(unusual_records)

print("\nTotal unusual records:",
      len(unusual_records))

# 8. Visualize the results
normal = df[df["Anomaly"] == 1]
unusual = df[df["Anomaly"] == -1]

plt.scatter(
    normal["Temperature"],
    normal["Humidity"],
    label="Normal Weather"
)

plt.scatter(
    unusual["Temperature"],
    unusual["Humidity"],
    label="Unusual Weather",
    marker="x"
)

plt.xlabel("Temperature (C)")
plt.ylabel("Humidity (%)")
plt.title("WeatherLens - Anomaly Detection")
plt.legend()
plt.grid(True)

plt.show()
