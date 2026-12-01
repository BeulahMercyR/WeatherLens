
from flask import Flask, jsonify
from flask_cors import CORS
import pandas as pd
from sklearn.ensemble import IsolationForest

app = Flask(__name__)
CORS(app)

# Sample weather data
weather_data = {
    "City": [
        "Chennai", "Chennai", "Chennai",
        "Chennai", "Chennai", "Chennai",
        "Chennai", "Chennai", "Chennai",
        "Chennai", "Chennai", "Chennai",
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

df = pd.DataFrame(weather_data)

# Machine learning model
features = df[["Temperature", "Humidity", "Rainfall"]]

model = IsolationForest(
    contamination=0.15,
    random_state=42
)

df["Anomaly"] = model.fit_predict(features)

df["Status"] = df["Anomaly"].apply(
    lambda value: "Unusual" if value == -1 else "Normal"
)

# API route
@app.route("/weather")
def get_weather():

    results = df.to_dict(orient="records")

    return jsonify(results)

# Start server
if __name__ == "__main__":
    app.run(debug=True)
