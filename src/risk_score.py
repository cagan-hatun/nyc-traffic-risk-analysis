"""
Risk score computation: loading weather data,
calculating time/weather-based multipliers, and analyzing route risk.
"""

import os
import requests
import pandas as pd
from datetime import date
from dotenv import load_dotenv
from src.grid_utils import (
    get_route_coords,
    get_route_coords_alternatives,
    coords_to_grid_id,
)
from math import radians, sin, cos, sqrt, atan2

load_dotenv()


def _haversine_km(lat1, lon1, lat2, lon2):
    """İki koordinat arası büyük daire mesafesi (km)."""
    R = 6371.0
    dlat = radians(lat2 - lat1)
    dlon = radians(lon2 - lon1)
    a = (sin(dlat/2)**2 +
         cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon/2)**2)
    return 2 * R * atan2(sqrt(a), sqrt(1-a))
TOMTOM_API_KEY = os.getenv("TOMTOM_API_KEY")


def load_weather(data_dir):
    path = f"{data_dir}/nyc_weather.csv"
    df = pd.read_csv(path, parse_dates=["date"])
    return df


def get_live_weather(lat=40.7128, lon=-74.0060, target_date=None):
    """
    Open-Meteo API'dan hava verisini ceker.
    target_date: None ise anlik, string ise o gune ait forecast.
    Referans: Open-Meteo (2024), ERA5 tabanli tahmin verisi.
    """
    try:
        if target_date is None:
            url = "https://api.open-meteo.com/v1/forecast"
            params = {
                "latitude" : lat,
                "longitude": lon,
                "current"  : ["temperature_2m", "precipitation",
                              "snowfall", "weathercode", "windspeed_10m"],
                "timezone" : "America/New_York"
            }
            response = requests.get(url, params=params, timeout=10)
            data     = response.json()
            current  = data["current"]
            return {
                "temperature"  : current.get("temperature_2m", 10.0),
                "precipitation": current.get("precipitation", 0.0),
                "snowfall"     : current.get("snowfall", 0.0),
                "windspeed"    : current.get("windspeed_10m", 0.0),
                "weathercode"  : current.get("weathercode", 0),
                "source"       : "live"
            }
        else:
            url = "https://api.open-meteo.com/v1/forecast"
            params = {
                "latitude"  : lat,
                "longitude" : lon,
                "daily"     : ["temperature_2m_mean", "precipitation_sum",
                               "snowfall_sum", "windspeed_10m_max"],
                "timezone"  : "America/New_York",
                "start_date": target_date,
                "end_date"  : target_date
            }
            response = requests.get(url, params=params, timeout=10)
            data     = response.json()
            daily    = data.get("daily", {})
            return {
                "temperature"  : (daily.get("temperature_2m_mean") or [10.0])[0],
                "precipitation": (daily.get("precipitation_sum")    or [0.0])[0],
                "snowfall"     : (daily.get("snowfall_sum")         or [0.0])[0],
                "windspeed"    : (daily.get("windspeed_10m_max")    or [0.0])[0],
                "weathercode"  : 0,
                "source"       : "forecast"
            }
    except Exception as e:
        print(f"Open-Meteo API hatasi: {e}")
        return {
            "temperature"  : 10.0,
            "precipitation": 0.0,
            "snowfall"     : 0.0,
            "windspeed"    : 0.0,
            "weathercode"  : 0,
            "source"       : "fallback"
        }


def get_seasonal_estimate(month):
    """
    15 gun otesi icin mevsimsel ortalama hava tahmini.
    NYC 2022-2026 verisinden hesaplanan istatistiksel ortalamalar.
    """
    seasonal = {
        "winter": {"temperature": 2.0,  "precipitation": 3.5,
                   "snowfall": 0.8, "windspeed": 15.0},
        "spring": {"temperature": 14.0, "precipitation": 2.8,
                   "snowfall": 0.0, "windspeed": 12.0},
        "summer": {"temperature": 27.0, "precipitation": 2.1,
                   "snowfall": 0.0, "windspeed": 10.0},
        "fall"  : {"temperature": 13.0, "precipitation": 3.2,
                   "snowfall": 0.0, "windspeed": 13.0},
    }
    season = ("winter" if month in [12, 1, 2] else
              "spring" if month in [3, 4, 5]  else
              "summer" if month in [6, 7, 8]  else "fall")
    return {**seasonal[season], "weathercode": 0, "source": "seasonal_estimate"}


def get_tomtom_traffic(origin_lat, origin_lon, dest_lat, dest_lon):
    """
    TomTom Routing API ile anlik ETA ve trafik gecikmesini hesaplar.
    Referans: TomTom Developer Portal (2024).
    """
    if not TOMTOM_API_KEY:
        return {"eta_minutes": None, "delay_minutes": None, "source": "no_key"}
    try:
        url = (
            f"https://api.tomtom.com/routing/1/calculateRoute/"
            f"{origin_lat},{origin_lon}:{dest_lat},{dest_lon}/json"
        )
        params = {
            "key"                : TOMTOM_API_KEY,
            "traffic"            : "true",
            "travelMode"         : "car",
            "routeType"          : "fastest",
            "computeTravelTimeFor": "all"
        }
        response = requests.get(url, params=params, timeout=10)
        data     = response.json()
        route    = data["routes"][0]["summary"]

        travel_time     = route.get("travelTimeInSeconds", 0)
        no_traffic_time = route.get("noTrafficTravelTimeInSeconds", 0)
        delay           = travel_time - no_traffic_time

        return {
            "eta_minutes"       : round(travel_time / 60, 1),
            "no_traffic_minutes": round(no_traffic_time / 60, 1),
            "delay_minutes"     : round(delay / 60, 1),
            "distance_km"       : round(route.get("lengthInMeters", 0) / 1000, 2),
            "source"            : "tomtom"
        }
    except Exception as e:
        print(f"TomTom Routing API hatasi: {e}")
        return {"eta_minutes": None, "delay_minutes": None, "source": "error"}


def get_tomtom_traffic_via_polyline(origin_lat, origin_lon,
                                     dest_lat, dest_lon,
                                     route_coords):
    """
    TomTom'a OSRM rotasının polyline'ını supportingPoints olarak
    gönderir; TomTom rotayı birebir yeniden inşa ederek o yola özel
    trafik gecikmesini döndürür.

    Akademik dayanak: TomTom Routing API, INRIX ve HERE ile birlikte
    akademik literatürde standart kabul gören Floating Car Data (FCD)
    sağlayıcılarındandır (Eastern Transportation Coalition 2020
    doğrulaması; Bachechi vd. 2021). supportingPoints parametresi
    dış kaynaklı rotayı birebir takip eden trafik analizi sağlar
    (TomTom Developer Portal 2025).
    """
    if not TOMTOM_API_KEY:
        return {"eta_minutes": None, "delay_minutes": None, "source": "no_key"}

    if len(route_coords) > 30:
        step = max(1, len(route_coords) // 30)
        sampled = route_coords[::step]
        if sampled[-1] != route_coords[-1]:
            sampled.append(route_coords[-1])
    else:
        sampled = route_coords

    supporting_points = [
        {"latitude": lat, "longitude": lon} for lat, lon in sampled
    ]

    try:
        url = (
            f"https://api.tomtom.com/routing/1/calculateRoute/"
            f"{origin_lat},{origin_lon}:{dest_lat},{dest_lon}/json"
        )
        params = {
            "key":        TOMTOM_API_KEY,
            "traffic":    "true",
            "travelMode": "car",
            "routeType":  "fastest",
            "computeTravelTimeFor": "all",
        }
        body = {"supportingPoints": supporting_points}
        response = requests.post(url, params=params, json=body, timeout=15)
        data = response.json()
        route = data["routes"][0]["summary"]
        travel_time     = route.get("travelTimeInSeconds", 0)
        no_traffic_time = route.get("noTrafficTravelTimeInSeconds", 0)
        delay = travel_time - no_traffic_time
        return {
            "eta_minutes":        round(travel_time / 60, 1),
            "no_traffic_minutes": round(no_traffic_time / 60, 1),
            "delay_minutes":      round(delay / 60, 1),
            "distance_km":        round(route.get("lengthInMeters", 0) / 1000, 2),
            "source":             "tomtom_supportingpoints",
        }
    except Exception as e:
        print(f"TomTom supportingPoints hatası: {e}")
        return {"eta_minutes": None, "delay_minutes": None, "source": "error"}


def get_traffic_multiplier(delay_minutes):
    multiplier = 1.0
    if delay_minutes is not None:
        if delay_minutes > 20:
            multiplier *= 1.20
        elif delay_minutes > 10:
            multiplier *= 1.10
        elif delay_minutes > 5:
            multiplier *= 1.05
    return round(multiplier, 2)


def get_risk_multiplier(hour, day_of_week, month, precipitation=0.0,
                        snowfall=0.0, windspeed=0.0):
    multiplier = 1.0

    if (7 <= hour <= 9) or (16 <= hour <= 18):
        multiplier *= 1.30
    elif hour >= 22 or hour <= 5:
        multiplier *= 1.20

    if day_of_week >= 5:
        multiplier *= 1.10

    if month in (12, 1, 2):
        multiplier *= 1.15

    if snowfall > 2:
        multiplier *= 1.25
    elif snowfall > 0:
        multiplier *= 1.10

    if precipitation > 10:
        multiplier *= 1.15
    elif precipitation > 2:
        multiplier *= 1.08

    if windspeed > 50:
        multiplier *= 1.10
    elif windspeed > 30:
        multiplier *= 1.05

    return round(multiplier, 2)


def analyze_route(
    origin_name, origin_lat, origin_lon,
    dest_name, dest_lat, dest_lon,
    travel_date, travel_hour,
    grid, df_weather
):
    coords = get_route_coords(origin_lat, origin_lon, dest_lat, dest_lon)
    if coords is None:
        return None

   
    grid_distances = {}
    for i in range(len(coords) - 1):
        lat1, lon1 = coords[i]
        lat2, lon2 = coords[i + 1]
        gid = coords_to_grid_id(lat1, lon1)
        seg_km = _haversine_km(lat1, lon1, lat2, lon2)
        grid_distances[gid] = grid_distances.get(gid, 0.0) + seg_km

    total_route_km = sum(grid_distances.values())

    route_grid_ids = list(dict.fromkeys(
        coords_to_grid_id(lat, lon) for lat, lon in coords
    ))

    grid_point_lists: dict = {}
    for lat, lon in coords:
        gid = coords_to_grid_id(lat, lon)
        grid_point_lists.setdefault(gid, []).append((lat, lon))
    grid_route_points: dict = {}
    for gid, points in grid_point_lists.items():
        grid_route_points[gid] = (
            sum(p[0] for p in points) / len(points),
            sum(p[1] for p in points) / len(points),
        )

    matched = grid[grid["GRID_ID"].isin(route_grid_ids)].copy()
    matched["distance_km"] = matched["GRID_ID"].map(grid_distances).fillna(0.0)
    matched["distance_weight"] = (
        matched["distance_km"] / total_route_km if total_route_km > 0 else 0.0
    )

    today     = date.today()
    travel_dt = pd.Timestamp(travel_date).date()
    days_diff = (travel_dt - today).days
    mid_lat   = (origin_lat + dest_lat) / 2
    mid_lon   = (origin_lon + dest_lon) / 2

    print(f"[DEBUG] travel_date={travel_date!r}, today={today}, days_diff={days_diff}")

  
    if days_diff <= 0:
        weather = get_live_weather(lat=mid_lat, lon=mid_lon)
    elif 1 <= days_diff <= 15:
        weather = get_live_weather(lat=mid_lat, lon=mid_lon,
                                   target_date=travel_date)
    else:
        weather = get_seasonal_estimate(month=pd.Timestamp(travel_date).month)

    print(f"[DEBUG] weather source={weather.get('source')}, weather={weather}")

    precipitation = weather.get("precipitation", 0.0)
    snowfall      = weather.get("snowfall", 0.0)
    windspeed     = weather.get("windspeed", 0.0)

    if days_diff <= 0:
        traffic      = get_tomtom_traffic(origin_lat, origin_lon,
                                          dest_lat, dest_lon)
        traffic_mult = get_traffic_multiplier(
            delay_minutes=traffic.get("delay_minutes")
        )
    else:
        traffic      = {"source": "not_available"}
        traffic_mult = 1.0

    dt = pd.Timestamp(travel_date)
    risk_multiplier = get_risk_multiplier(
        hour=travel_hour,
        day_of_week=dt.dayofweek,
        month=dt.month,
        precipitation=precipitation,
        snowfall=snowfall,
        windspeed=windspeed,
    )

    total_multiplier = round(risk_multiplier * traffic_mult, 2)

    matched["ADJUSTED_SCORE"] = (
        matched["DANGER_SCORE"] * total_multiplier
    ).round(2)

    top5_records = (
        matched.nlargest(5, "ADJUSTED_SCORE")[
            ["GRID_ID", "merkez_lat", "merkez_lon",
             "RISK_LEVEL", "DANGER_SCORE", "ADJUSTED_SCORE",
             "kaza_sayisi", "gece_orani"]
        ]
        .reset_index(drop=True)
        .to_dict(orient="records")
    )
    for rec in top5_records:
        pt = grid_route_points.get(rec["GRID_ID"])
        if pt:
            rec["merkez_lat"] = pt[0]
            rec["merkez_lon"] = pt[1]
    top5 = top5_records


    if not matched.empty and total_route_km > 0:
        overall_score = round(
            float((matched["DANGER_SCORE"] * matched["distance_weight"]).sum()),
            4
        )
    else:
        overall_score = None

    risk_counts = (
        matched["RISK_LEVEL"].value_counts().to_dict()
        if not matched.empty else {}
    )

    return {
        "route_grids"       : matched,
        "top5"              : top5,
        "risk_multiplier"   : risk_multiplier,
        "traffic_multiplier": traffic_mult,
        "total_multiplier"  : total_multiplier,
        "overall_score"     : overall_score,
        "risk_counts"       : risk_counts,
        "weather"           : weather,
        "traffic"           : traffic,
    }


def analyze_route_multi(
    origin_name, origin_lat, origin_lon,
    dest_name, dest_lat, dest_lon,
    travel_date, travel_hour,
    grid, df_weather
):
    """
    Çok-rotalı analiz: OSRM'den max 3 alternatif rota alır, her biri
    için Wang vd. (2025) Eq. (13) mesafe-ağırlıklı risk skoru ve
    TomTom supportingPoints ile rotaya özel trafik gecikmesi
    hesaplar. Hava ve zamansal çarpanlar tüm rotalara ortak uygulanır
    (Hu vd. 2020 semi-dynamic yaklaşım).
    """
    routes_data = get_route_coords_alternatives(
        origin_lat, origin_lon, dest_lat, dest_lon
    )
    if not routes_data:
        return None

    today     = date.today()
    travel_dt = pd.Timestamp(travel_date).date()
    days_diff = (travel_dt - today).days
    mid_lat_overall = (origin_lat + dest_lat) / 2
    mid_lon_overall = (origin_lon + dest_lon) / 2

    if days_diff <= 0:
        weather = get_live_weather(lat=mid_lat_overall, lon=mid_lon_overall)
    elif 1 <= days_diff <= 15:
        weather = get_live_weather(lat=mid_lat_overall, lon=mid_lon_overall,
                                   target_date=travel_date)
    else:
        weather = get_seasonal_estimate(month=pd.Timestamp(travel_date).month)

    precipitation = weather.get("precipitation", 0.0)
    snowfall      = weather.get("snowfall", 0.0)
    windspeed     = weather.get("windspeed", 0.0)

    dt = pd.Timestamp(travel_date)
    risk_multiplier = get_risk_multiplier(
        hour=travel_hour,
        day_of_week=dt.dayofweek,
        month=dt.month,
        precipitation=precipitation,
        snowfall=snowfall,
        windspeed=windspeed,
    )

    analyzed_routes = []
    for idx, route in enumerate(routes_data):
        coords = route["coords"]

        if days_diff <= 0:
            traffic = get_tomtom_traffic_via_polyline(
                origin_lat, origin_lon,
                dest_lat, dest_lon,
                coords,
            )
            traffic_mult = get_traffic_multiplier(
                delay_minutes=traffic.get("delay_minutes")
            )
        else:
            traffic = {"source": "not_available"}
            traffic_mult = 1.0

        total_multiplier = round(risk_multiplier * traffic_mult, 2)

        route_grid_ids = list(dict.fromkeys(
            coords_to_grid_id(lat, lon) for lat, lon in coords
        ))

        grid_point_lists_r: dict = {}
        for lat, lon in coords:
            gid = coords_to_grid_id(lat, lon)
            grid_point_lists_r.setdefault(gid, []).append((lat, lon))
        grid_route_points_r: dict = {}
        for gid, points in grid_point_lists_r.items():
            grid_route_points_r[gid] = (
                sum(p[0] for p in points) / len(points),
                sum(p[1] for p in points) / len(points),
            )

        matched = grid[grid["GRID_ID"].isin(route_grid_ids)].copy()

        grid_distances = {}
        for i in range(len(coords) - 1):
            lat1, lon1 = coords[i]
            lat2, lon2 = coords[i + 1]
            gid = coords_to_grid_id(lat1, lon1)
            seg_km = _haversine_km(lat1, lon1, lat2, lon2)
            grid_distances[gid] = grid_distances.get(gid, 0.0) + seg_km

        total_route_km = sum(grid_distances.values())
        matched["distance_km"] = matched["GRID_ID"].map(grid_distances).fillna(0.0)
        matched["distance_weight"] = (
            matched["distance_km"] / total_route_km if total_route_km > 0 else 0.0
        )


        grid_to_level = dict(zip(matched["GRID_ID"], matched["RISK_LEVEL"]))
        coord_levels = []
        for lat, lon in coords:
            gid = coords_to_grid_id(lat, lon)
            coord_levels.append(grid_to_level.get(gid, "Bilinmiyor"))

        matched["ADJUSTED_SCORE"] = (
            matched["DANGER_SCORE"] * total_multiplier
        ).round(2)

        if not matched.empty and total_route_km > 0:
            overall_score = round(
                float((matched["DANGER_SCORE"] * matched["distance_weight"]).sum()) / 100,
                4
            )
        else:
            overall_score = None

        top5_records_r = (
            matched.nlargest(5, "ADJUSTED_SCORE")[
                ["GRID_ID", "merkez_lat", "merkez_lon",
                 "RISK_LEVEL", "DANGER_SCORE", "ADJUSTED_SCORE",
                 "kaza_sayisi", "gece_orani"]
            ]
            .reset_index(drop=True)
            .to_dict(orient="records")
        )
        for rec in top5_records_r:
            pt = grid_route_points_r.get(rec["GRID_ID"])
            if pt:
                rec["merkez_lat"] = pt[0]
                rec["merkez_lon"] = pt[1]
        top5 = top5_records_r

        risk_counts = (
            matched["RISK_LEVEL"].value_counts().to_dict()
            if not matched.empty else {}
        )

        analyzed_routes.append({
            "route_index":         idx,
            "coords":              coords,
            "coord_levels":        coord_levels,
            "overall_score":       overall_score,
            "risk_counts":         risk_counts,
            "top5":                top5,
            "traffic":             traffic,
            "traffic_multiplier":  traffic_mult,
            "total_multiplier":    total_multiplier,
            "osrm_duration_sec":   route["duration_sec"],
            "osrm_distance_m":     route["distance_m"],
            "label":               None,
        })

    if analyzed_routes:
        def _eta(r):
            t = r.get("traffic", {})
            if t.get("eta_minutes") is not None:
                return t["eta_minutes"]
            return r["osrm_duration_sec"] / 60.0

        fastest_idx = min(range(len(analyzed_routes)),
                          key=lambda i: _eta(analyzed_routes[i]))
        scores = [r["overall_score"] if r["overall_score"] is not None
                  else float("inf") for r in analyzed_routes]
        safest_idx = scores.index(min(scores))

        for i, r in enumerate(analyzed_routes):
            if i == fastest_idx and i == safest_idx:
                r["label"] = "en_hizli_ve_guvenli"
            elif i == fastest_idx:
                r["label"] = "en_hizli"
            elif i == safest_idx:
                r["label"] = "en_guvenli"
            else:
                r["label"] = "denge"

    return {
        "routes":          analyzed_routes,
        "risk_multiplier": risk_multiplier,
        "weather":         weather,
        "days_diff":       days_diff,
    }