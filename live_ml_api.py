

from flask import Flask, jsonify, request
from flask_cors import CORS
from urllib.request import urlopen
from urllib.parse import urlencode
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import pandas as pd
import json

app = Flask(__name__)
CORS(app)

# City names and their locations
CITIES = {
    "Chennai": {
        "latitude": 13.0827,
        "longitude": 80.2707
    },
    "Trichy": {
        "latitude": 10.7905,
        "longitude": 78.7047
    },
    "Coimbatore": {
        "latitude": 11.0168,
        "longitude": 76.9558
    }
}

@app.route("/")
def home():
    return "WeatherLens Multi-City ML API is running!"

@app.route("/live-weather")
def live_weather():

    # Get selected city from the webpage
    city = request.args.get("city", "Chennai")

    if city not in CITIES:
        return jsonify({
            "error": "City not supported"
        }), 400

    location = CITIES[city]

    try:
        parameters = {
            "latitude": location["latitude"],
            "longitude": location["longitude"],
            "current": (
                "temperature_2m,"
                "relative_humidity_2m,"
                "precipitation,"
                "wind_speed_10m"
            ),
            "hourly": (
                "temperature_2m,"
                "relative_humidity_2m,"
                "precipitation,"
                "wind_speed_10m"
            ),
            "past_days": 7,
            "forecast_days": 1,
            "timezone": "Asia/Kolkata"
        }

        url = (
            "https://api.open-meteo.com/v1/forecast?"
            + urlencode(parameters)
        )

        with urlopen(url, timeout=20) as response:
            weather_data = json.loads(
                response.read().decode()
            )

        hourly = weather_data["hourly"]

        history = pd.DataFrame({
            "temperature": hourly["temperature_2m"],
            "humidity": hourly["relative_humidity_2m"],
            "rainfall": hourly["precipitation"],
            "wind": hourly["wind_speed_10m"]
        })

        history = history.dropna()

        current = weather_data["current"]

        current_values = [[
            current["temperature_2m"],
            current["relative_humidity_2m"],
            current["precipitation"],
            current["wind_speed_10m"]
        ]]

        # Train ML model using recent hourly weather
        model = make_pipeline(
            StandardScaler(),
            IsolationForest(
                contamination=0.05,
                random_state=42
            )
        )

        model.fit(history)

        # Check current weather
        prediction = model.predict(
            current_values
        )[0]

        if prediction == -1:
            status = "Unusual"
        else:
            status = "Normal"

        result = {
            "city": city,
            "temperature": current["temperature_2m"],
            "humidity": current["relative_humidity_2m"],
            "rainfall": current["precipitation"],
            "wind_speed": current["wind_speed_10m"],
            "status": status,
            "model": "Isolation Forest",
            "history_hours": len(history),
            "updated": current["time"]
        }

        return jsonify(result)

    except Exception as error:
        return jsonify({
            "error": str(error)
        }), 500

if __name__ == "__main__":
    app.run(
        debug=True,
        port=5001
    )
