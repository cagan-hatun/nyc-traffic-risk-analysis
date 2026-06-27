"""
FastAPI - NYC Traffic Risk Analysis API
"""

import sys
sys.path.append(r'C:\Users\Lenovo\Desktop\traffic_analysis')

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pandas as pd
import requests
from datetime import date, timedelta, datetime

from src.grid_utils import load_grid
from src.risk_score import load_weather, analyze_route, analyze_route_multi, get_live_weather
from src.prophet_model import load_model, predict_next_days, predict_single_date

app = FastAPI(title="NYC Traffic Risk API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)

DATA_DIR   = r'C:\Users\Lenovo\Desktop\traffic_analysis\data'
MODELS_DIR = r'C:\Users\Lenovo\Desktop\traffic_analysis\models'

grid       = load_grid(DATA_DIR)

import os
import numpy as np

collisions_path = os.path.join(DATA_DIR, 'collisions_clean.csv')
df_collisions = pd.read_csv(
    collisions_path,
    usecols=['BOROUGH', 'LATITUDE', 'LONGITUDE'],
    low_memory=False
)
df_collisions = df_collisions[df_collisions['BOROUGH'].notna()].copy()

LAT_STEP = 0.004
LON_STEP = 0.005
df_collisions['GRID_ID'] = (
    (df_collisions['LATITUDE'] / LAT_STEP).astype(int).astype(str) + '_' +
    (df_collisions['LONGITUDE'] / LON_STEP).astype(int).astype(str)
)

borough_map = (
    df_collisions.groupby('GRID_ID')['BOROUGH']
    .agg(lambda x: x.mode()[0] if len(x) > 0 else 'Unknown')
)

print(f"Borough esleme: {len(borough_map)} hucre eslendi")

df_weather = load_weather(DATA_DIR)
model      = load_model(MODELS_DIR)

print(f"Grid: {len(grid)} hucre yuklendi")
print(f"Hava: {len(df_weather)} gun yuklendi")
print(f"Model: yuklendi")


class RouteRequest(BaseModel):
    origin_name : str
    origin_lat  : float
    origin_lon  : float
    dest_name   : str
    dest_lat    : float
    dest_lon    : float
    travel_date : str   
    travel_hour : int  


class ForecastRequest(BaseModel):
    date        : str           
    temperature : float = 10.0
    precipitation: float = 0.0
    snowfall    : float = 0.0


@app.post("/route-risk")
def route_risk(req: RouteRequest):
    result = analyze_route_multi(
        origin_name=req.origin_name,
        origin_lat=req.origin_lat,
        origin_lon=req.origin_lon,
        dest_name=req.dest_name,
        dest_lat=req.dest_lat,
        dest_lon=req.dest_lon,
        travel_date=req.travel_date,
        travel_hour=req.travel_hour,
        grid=grid,
        df_weather=df_weather,
    )

    if result is None:
        raise HTTPException(status_code=500, detail="Rota hesaplanamadi")

    return result


@app.post("/forecast/single")
def forecast_single(req: ForecastRequest):
    result = predict_single_date(
        model=model,
        date_str=req.date,
        temperature=req.temperature,
        precipitation=req.precipitation,
        snowfall=req.snowfall,
    )
    return result


@app.get("/forecast/next90")
def forecast_next90():
    forecast_df = predict_next_days(model=model, df_weather=df_weather, days=90)
    return forecast_df[["ds", "yhat", "yhat_lower", "yhat_upper"]].to_dict(orient="records")


@app.get("/grid-stats")
def grid_stats():
    df = grid[["GRID_ID", "merkez_lat", "merkez_lon",
               "DANGER_SCORE", "RISK_LEVEL", "kaza_sayisi"]].copy()
    df["BOROUGH"] = df["GRID_ID"].map(borough_map).fillna("Unknown")
    return df.to_dict(orient="records")


@app.get("/temporal-factors")
def temporal_factors():
    now = datetime.now()
    weather = get_live_weather()

    hour       = now.hour
    dow        = now.weekday()
    month      = now.month
    precip     = weather.get("precipitation", 0.0)
    snowfall   = weather.get("snowfall", 0.0)
    windspeed  = weather.get("windspeed", 0.0)

    if 7 <= hour <= 9:
        peak_mult  = 1.30
        peak_label = "07:00 - 09:00"
        peak_dir   = "up"
    elif 16 <= hour <= 18:
        peak_mult  = 1.30
        peak_label = "16:00 - 18:00"
        peak_dir   = "up"
    elif hour >= 22 or hour <= 5:
        peak_mult  = 1.20
        peak_label = f"{hour:02d}:00 - Gece"
        peak_dir   = "up"
    else:
        peak_mult  = 1.00
        peak_label = f"{hour:02d}:00 - Normal"
        peak_dir   = "neutral"

    if snowfall > 2:
        rain_mult  = 1.25
        rain_label = "Karlı"
    elif snowfall > 0:
        rain_mult  = 1.10
        rain_label = "Hafif Kar"
    elif precip > 10:
        rain_mult  = 1.15
        rain_label = "Şiddetli Yağış"
    elif precip > 2:
        rain_mult  = 1.08
        rain_label = "Orta Yağış"
    else:
        rain_mult  = 1.00
        rain_label = "Yok"

    if dow >= 5:
        weekend_mult  = 1.10
        weekend_label = "Hafta Sonu"
        weekend_dir   = "up"
    else:
        weekend_mult  = 0.95
        weekend_label = "Hafta İçi"
        weekend_dir   = "down"

    temp = weather.get("temperature", 10.0)
    if temp < 0:
        temp_mult  = 1.15
        temp_label = "Dondurucu"
    elif temp < 5:
        temp_mult  = 1.08
        temp_label = "Soğuk"
    elif temp > 35:
        temp_mult  = 1.05
        temp_label = "Çok Sıcak"
    else:
        temp_mult  = 0.97
        temp_label = "Nötr"

    return {
        "peak_hour"   : {"multiplier": peak_mult,    "label": peak_label,    "direction": peak_dir},
        "precipitation": {"multiplier": rain_mult,   "label": rain_label},
        "weekend"     : {"multiplier": weekend_mult, "label": weekend_label, "direction": weekend_dir},
        "temperature" : {"multiplier": temp_mult,    "label": temp_label},
        "weather"     : weather,
        "timestamp"   : now.isoformat(),
    }


@app.get("/hourly-risk")
def hourly_risk():
    path = os.path.join(DATA_DIR, "collisions_clean.csv")
    df   = pd.read_csv(path, usecols=["CRASH TIME"], low_memory=False)
    df["hour"] = pd.to_datetime(
        df["CRASH TIME"], format="%H:%M", errors="coerce"
    ).dt.hour
    df = df.dropna(subset=["hour"])

    counts = df["hour"].value_counts().sort_index()

    all_hours  = pd.Series(0, index=range(24))
    counts     = all_hours.add(counts, fill_value=0)
    normalized = (counts / counts.max()).round(4)

    result = []
    for h in range(24):
        val = float(normalized.get(h, 0))
        if val >= 0.6:
            level = "Yuksek"
        elif val >= 0.3:
            level = "Orta"
        else:
            level = "Dusuk"
        result.append({"hour": h, "value": val, "level": level})

    return result


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/forecast/next7")
def forecast_next7():
    today = date.today()
    end_date = today + timedelta(days=6)

    weather_url = (
        "https://api.open-meteo.com/v1/forecast"
        f"?latitude=40.7128&longitude=-74.0060"
        f"&daily=temperature_2m_mean,precipitation_sum,snowfall_sum"
        f"&start_date={today}&end_date={end_date}"
        f"&timezone=America%2FNew_York"
    )

    try:
        weather_resp = requests.get(weather_url, timeout=10)
        weather_data = weather_resp.json()
        dates      = weather_data["daily"]["time"]
        temps      = weather_data["daily"]["temperature_2m_mean"]
        precips    = weather_data["daily"]["precipitation_sum"]
        snowfalls  = weather_data["daily"]["snowfall_sum"]
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Hava verisi alinamadi: {e}")

    results = []
    for i in range(len(dates)):
        pred = predict_single_date(
            model=model,
            date_str=dates[i],
            temperature=temps[i] if temps[i] is not None else 10.0,
            precipitation=precips[i] if precips[i] is not None else 0.0,
            snowfall=snowfalls[i] if snowfalls[i] is not None else 0.0,
        )
        pred["weather"] = {
            "temperature": temps[i],
            "precipitation": precips[i],
            "snowfall": snowfalls[i],
        }
        results.append(pred)

    return results


@app.get("/season-crash-stats")
def season_crash_stats():
    """
    Geçmiş kaza verisini mevsime göre gruplandırır, her mevsim için
    günlük ortalama kaza sayısını döndürür.

    Mevsim atama (kuzey yarımküre):
      Aralık-Şubat → Kış
      Mart-Mayıs  → İlkbahar
      Haziran-Ağustos → Yaz
      Eylül-Kasım → Sonbahar
    """
    try:
        from pathlib import Path

        BASE_DIR  = Path(__file__).parent.parent
        coll_path = BASE_DIR / "data" / "collisions_clean.csv"

        df_coll = pd.read_csv(coll_path, parse_dates=["CRASH DATE"])
        df_coll["date"]  = pd.to_datetime(df_coll["CRASH DATE"]).dt.normalize()
        df_coll["month"] = df_coll["date"].dt.month

        def to_season(m):
            if m in (12, 1, 2):  return "Kış"
            if m in (3, 4, 5):   return "İlkbahar"
            if m in (6, 7, 8):   return "Yaz"
            return "Sonbahar"

        df_coll["season"] = df_coll["month"].apply(to_season)

        daily = (
            df_coll.groupby(["date", "season"]).size()
            .reset_index(name="crash_count")
        )
        agg       = daily.groupby("season")["crash_count"].mean().round(1)
        day_count = daily.groupby("season").size()

        seasons = ["İlkbahar", "Yaz", "Sonbahar", "Kış"]
        result = [
            {
                "category":          s,
                "avg_daily_crashes": float(agg.get(s, 0.0)),
                "day_count":         int(day_count.get(s, 0)),
            }
            for s in seasons
        ]
        return {"data": result, "source": "historical"}

    except Exception as e:
        print(f"season_crash_stats hatası: {e}")
        return {"data": [], "error": str(e)}


@app.get("/hourly-grid-stats")
def hourly_grid_stats():
    """
    Her grid için 24 saatlik kaza dağılımını döndürür.
    Frontend bir kez yükler, slider hareketlerinde cache'den okur.

    Dönüş: {
        "hourly_counts": {
            "<GRID_ID>": [count_h0, count_h1, ..., count_h23]
        },
        "global_max": int
    }
    """
    try:
        from pathlib import Path

        BASE_DIR  = Path(__file__).parent.parent
        coll_path = BASE_DIR / "data" / "collisions_clean.csv"

        df_coll = pd.read_csv(coll_path)

        if "CRASH_TIME" in df_coll.columns:
            df_coll["hour"] = pd.to_datetime(
                df_coll["CRASH_TIME"], format="%H:%M", errors="coerce"
            ).dt.hour
        elif "CRASH TIME" in df_coll.columns:
            df_coll["hour"] = pd.to_datetime(
                df_coll["CRASH TIME"], format="%H:%M", errors="coerce"
            ).dt.hour
        else:
            return {"hourly_counts": {}, "global_max": 0,
                    "error": "CRASH_TIME kolonu bulunamadı"}

        df_coll = df_coll.dropna(subset=["hour"])
        df_coll["hour"] = df_coll["hour"].astype(int)

        if "GRID_ID" not in df_coll.columns:
            from src.grid_utils import coords_to_grid_id
            if "LATITUDE" in df_coll.columns and "LONGITUDE" in df_coll.columns:
                df_coll["GRID_ID"] = df_coll.apply(
                    lambda r: coords_to_grid_id(r["LATITUDE"], r["LONGITUDE"]),
                    axis=1
                )
            else:
                return {"hourly_counts": {}, "global_max": 0,
                        "error": "GRID_ID veya LAT/LON bulunamadı"}

        pivot = df_coll.pivot_table(
            index="GRID_ID", columns="hour", aggfunc="size", fill_value=0
        )
        for h in range(24):
            if h not in pivot.columns:
                pivot[h] = 0
        pivot = pivot[sorted(pivot.columns)]

        hourly_counts = {
            grid_id: [int(v) for v in row.values]
            for grid_id, row in pivot.iterrows()
        }
        global_max = int(pivot.values.max()) if pivot.size > 0 else 0

        return {"hourly_counts": hourly_counts, "global_max": global_max}

    except Exception as e:
        print(f"hourly_grid_stats hatası: {e}")
        return {"hourly_counts": {}, "global_max": 0, "error": str(e)}


@app.get("/health-check")
def health_check():
    """Nominatim, TomTom, Open-Meteo dış servisleri kontrol eder."""
    import time

    services = {}

    t0 = time.time()
    try:
        r = requests.get(
            "https://nominatim.openstreetmap.org/search",
            params={"q": "New York", "format": "json", "limit": 1},
            headers={"User-Agent": "nyc-traffic-risk-analysis"},
            timeout=5,
        )
        r.raise_for_status()
        services["nominatim"] = {
            "ok": True,
            "latency_ms": round((time.time() - t0) * 1000),
        }
    except Exception as e:
        services["nominatim"] = {"ok": False, "latency_ms": None,
                                  "message": str(e)[:120]}

    t0 = time.time()
    tomtom_key = os.getenv("TOMTOM_API_KEY")
    if not tomtom_key:
        services["tomtom"] = {"ok": False, "latency_ms": None,
                              "message": "API anahtarı yok"}
    else:
        try:
            r = requests.get(
                "https://api.tomtom.com/routing/1/calculateRoute/"
                "40.7128,-74.006:40.7138,-74.005/json",
                params={"key": tomtom_key, "traffic": "false"},
                timeout=5,
            )
            r.raise_for_status()
            services["tomtom"] = {
                "ok": True,
                "latency_ms": round((time.time() - t0) * 1000),
            }
        except Exception as e:
            services["tomtom"] = {"ok": False, "latency_ms": None,
                                  "message": str(e)[:120]}

    t0 = time.time()
    try:
        r = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={"latitude": 40.7128, "longitude": -74.006,
                    "current": "temperature_2m"},
            timeout=5,
        )
        r.raise_for_status()
        services["openmeteo"] = {
            "ok": True,
            "latency_ms": round((time.time() - t0) * 1000),
        }
    except Exception as e:
        services["openmeteo"] = {"ok": False, "latency_ms": None,
                                  "message": str(e)[:120]}

    return {"services": services, "timestamp": int(time.time())}