"""Prophet model utilities: loading a trained model, generating multi-day forecasts, and predicting a single date."""

import joblib
import pandas as pd


def load_model(models_dir):
    """
    Prophet modelini yükler ve güven aralığını %95'e ayarlar.
    Akademik standart: %95 güven aralığı (interval_width=0.95).
    """
    path = f"{models_dir}/prophet_weather.pkl"
    model = joblib.load(path)
    model.interval_width = 0.95
    return model


def predict_next_days(model, df_weather, days=90):
    last_date = df_weather["date"].max()
    future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=days, freq="D")

    recent = df_weather.sort_values("date").tail(30)
    avg_temp = float(recent["temperature"].mean())
    avg_precip = float(recent["precipitation"].mean())
    avg_snow = float(recent["snowfall"].mean())

    future = pd.DataFrame({"ds": future_dates})
    future["temperature"] = avg_temp
    future["precipitation"] = avg_precip
    future["snowfall"] = avg_snow

    forecast = model.predict(future)
    return forecast


def predict_single_date(model, date_str, temperature=10.0, precipitation=0.0, snowfall=0.0):
    future = pd.DataFrame({
        "ds": [pd.Timestamp(date_str)],
        "temperature": [temperature],
        "precipitation": [precipitation],
        "snowfall": [snowfall],
    })
    forecast = model.predict(future)
    row = forecast.iloc[0]
    return {
        "date": date_str,
        "yhat": round(float(row["yhat"]), 4),
        "yhat_lower": round(float(row["yhat_lower"]), 4),
        "yhat_upper": round(float(row["yhat_upper"]), 4),
    }
