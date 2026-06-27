"""Grid utility functions: loading risk scores, mapping coordinates to grid IDs, and fetching route coordinates via OSRM."""

import pandas as pd
import requests


def load_grid(data_dir):
    path = f"{data_dir}/grid_risk_scores.csv"
    return pd.read_csv(path)


def coords_to_grid_id(lat, lon):
    lat_grid = int(lat / 0.004)
    lon_grid = int(lon / 0.005)
    return f"{lat_grid}_{lon_grid}"


def get_route_coords(origin_lat, origin_lon, dest_lat, dest_lon):
    url = (
        f"http://router.project-osrm.org/route/v1/driving/"
        f"{origin_lon},{origin_lat};{dest_lon},{dest_lat}"
        f"?overview=full&geometries=geojson"
    )
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        data = response.json()
        coordinates = data["routes"][0]["geometry"]["coordinates"]
        return [(lat, lon) for lon, lat in coordinates]
    except Exception:
        return None


def get_route_coords_alternatives(origin_lat, origin_lon, dest_lat, dest_lon):
    """
    OSRM'den max 3 alternatif rota döndürür.
    Google Maps Routes API standardı (max 3 alternatif) ve
    Berhanu vd. (2024) k=3 yaklaşımı esas alınmıştır.

    Dönüş: liste, her eleman {"coords": [...], "duration_sec": ...,
                              "distance_m": ...}
    """
    url = (
        f"http://router.project-osrm.org/route/v1/driving/"
        f"{origin_lon},{origin_lat};{dest_lon},{dest_lat}"
    )
    params = {
        "overview": "full",
        "geometries": "geojson",
        "alternatives": "true",
    }
    try:
        r = requests.get(url, params=params, timeout=10)
        r.raise_for_status()
        data = r.json()
        if data.get("code") != "Ok" or not data.get("routes"):
            return None
        result = []
        for route in data["routes"][:3]:
            coords = [(c[1], c[0]) for c in route["geometry"]["coordinates"]]
            result.append({
                "coords":       coords,
                "duration_sec": route.get("duration", 0),
                "distance_m":   route.get("distance", 0),
            })
        return result
    except Exception as e:
        print(f"OSRM alternatives hatası: {e}")
        return None
