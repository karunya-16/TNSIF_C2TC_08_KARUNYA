"""FlightSense dataset creation, loading, cleaning, and feature engineering."""

from __future__ import annotations

from pathlib import Path
import argparse
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET = BASE_DIR / "flightsense_dataset.csv"
AIRPORTS_FILE = BASE_DIR / "airport_stations.csv"
REVIEWS_FILE = BASE_DIR / "passenger_reviews.csv"

AIRLINES = {
    "IndiGo":            {"code": "6E", "base": 8,  "cancel": 0.011, "price": 1.00, "rating": 4.2, "weight": 0.34, "fleet": ["A320neo", "A321neo", "ATR 72-600"]},
    "Air India":         {"code": "AI", "base": 18, "cancel": 0.021, "price": 1.16, "rating": 3.8, "weight": 0.19, "fleet": ["A320neo", "A321neo", "B787-8"]},
    "Air India Express": {"code": "IX", "base": 14, "cancel": 0.018, "price": 0.94, "rating": 3.9, "weight": 0.13, "fleet": ["B737-800", "B737 MAX 8", "A320neo"]},
    "Akasa Air":         {"code": "QP", "base": 10, "cancel": 0.013, "price": 1.02, "rating": 4.3, "weight": 0.12, "fleet": ["B737 MAX 8"]},
    "Vistara":           {"code": "UK", "base": 7,  "cancel": 0.009, "price": 1.28, "rating": 4.4, "weight": 0.11, "fleet": ["A320neo", "A321neo", "B787-9"]},
    "SpiceJet":          {"code": "SG", "base": 25, "cancel": 0.032, "price": 0.92, "rating": 3.5, "weight": 0.11, "fleet": ["B737-800", "Q400"]},
}

ROUTES = [
    ("MAA", "DEL", 1740), ("DEL", "MAA", 1740),
    ("MAA", "BOM", 1030), ("BOM", "MAA", 1030),
    ("DEL", "BOM", 1150), ("BOM", "DEL", 1150),
    ("BLR", "DEL", 1740), ("DEL", "BLR", 1740),
    ("HYD", "DEL", 1250), ("DEL", "HYD", 1250),
    ("CCU", "DEL", 1300), ("DEL", "CCU", 1300),
    ("DEL", "GOI", 1510), ("GOI", "DEL", 1510),
    ("BOM", "GOI", 430),  ("GOI", "BOM", 430),
    ("MAA", "HYD", 500),  ("HYD", "MAA", 500),
    ("BLR", "BOM", 840),  ("BOM", "BLR", 840),
    ("MAA", "BLR", 290),  ("BLR", "MAA", 290),
    ("COK", "DEL", 2040), ("DEL", "COK", 2040),
    ("COK", "BLR", 365),  ("BLR", "COK", 365),
    ("AMD", "DEL", 775),  ("DEL", "AMD", 775),
    ("AMD", "BOM", 440),  ("BOM", "AMD", 440),
    ("PNQ", "DEL", 1170), ("DEL", "PNQ", 1170),
    ("JAI", "BOM", 920),  ("JAI", "DEL", 240),
    ("MAA", "CCU", 1370), ("CCU", "BOM", 1660),
    ("MAA", "IXM", 420),  ("MAA", "CJB", 425),
    ("LKO", "DEL", 420),  ("GAU", "DEL", 1455),
    ("BBI", "DEL", 1280), ("PAT", "DEL", 850),
    ("SXR", "DEL", 645),  ("IXC", "DEL", 240),
    ("TRV", "MAA", 620),  ("VTZ", "HYD", 510),
]

ROUTE_DISTANCES = {f"{o}-{d}": dist for o, d, dist in ROUTES}

AIRPORT_COORDS = {
    "MAA": (12.9941, 80.1709), "DEL": (28.5562, 77.1000),
    "BOM": (19.0896, 72.8656), "BLR": (13.1986, 77.7066),
    "HYD": (17.2403, 78.4294), "CCU": (22.6547, 88.4467),
    "GOI": (15.3808, 73.8314), "COK": (10.1520, 76.4019),
    "AMD": (23.0772, 72.6347), "PNQ": (18.5822, 73.9197),
    "JAI": (26.8242, 75.8122), "IXM": (9.8345, 78.0934),
    "CJB": (11.0290, 77.0434), "LKO": (26.7606, 80.8893),
    "GAU": (26.1061, 91.5859), "IXC": (30.6735, 76.7885),
    "TRV": (8.4821, 76.9201),  "IXE": (12.9613, 74.8901),
    "BBI": (20.2444, 85.8178), "PAT": (25.5913, 85.0880),
    "NAG": (21.0922, 79.0472), "IDR": (22.7217, 75.8011),
    "VNS": (25.4524, 82.8593), "SXR": (33.9871, 74.7743),
    "IXZ": (11.6412, 92.7297), "IXB": (26.6812, 88.3286),
    "VTZ": (17.7212, 83.2245), "STV": (21.1141, 72.7418),
    "RPR": (21.1804, 81.7388), "IXR": (23.3143, 85.3217),
    "IXA": (23.8870, 91.2404), "IXJ": (32.6891, 74.8374),
    "IXL": (34.1359, 77.5465), "UDR": (24.6177, 73.8961),
    "JDH": (26.2511, 73.0489), "ATQ": (31.7096, 74.7973),
    "DED": (30.1897, 78.1803), "VGA": (16.5304, 80.7968),
    "TIR": (13.6325, 79.5433), "TRZ": (10.7654, 78.7097),
    "BDQ": (22.3362, 73.2263), "RJA": (17.1104, 81.8182),
    "GAY": (24.7443, 84.9512), "DIB": (27.4839, 95.0169),
    "IMF": (24.7600, 93.8967), "AJL": (23.8406, 92.6197),
}

HUB_CONGESTION = {"DEL": 1.35, "BOM": 1.40, "BLR": 1.15, "MAA": 0.95, "CCU": 1.00, "HYD": 0.90}

DELAY_REASONS = [
    "Late Incoming Aircraft",
    "Air Traffic Congestion",
    "Weather / Fog",
    "Technical / Maintenance",
    "Crew / Operations",
    "Airport / Security",
]


def haversine_km(origin_code: str, destination_code: str) -> int:
    """Return known route distance or great-circle estimate between two Indian airports."""
    key = f"{origin_code}-{destination_code}"
    if key in ROUTE_DISTANCES:
        return ROUTE_DISTANCES[key]
    rev = f"{destination_code}-{origin_code}"
    if rev in ROUTE_DISTANCES:
        return ROUTE_DISTANCES[rev]
    c1 = AIRPORT_COORDS.get(origin_code)
    c2 = AIRPORT_COORDS.get(destination_code)
    if c1 and c2:
        lat1, lon1 = np.radians(c1)
        lat2, lon2 = np.radians(c2)
        dlat = lat2 - lat1
        dlon = lon2 - lon1
        a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
        return max(150, int(round(6371 * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a)))))
    return 1150


def _pick_delay_reason(delay_min: float, weather_severity: int, congestion: int, cancelled: int, rng) -> str:
    if not cancelled and delay_min < 20:
        return "None (On Time)"
    weights = np.array([0.30, 0.18, 0.12, 0.18, 0.14, 0.08], dtype=float)
    if weather_severity >= 2:
        weights[2] += 0.45
    elif weather_severity == 1:
        weights[2] += 0.15
    if congestion >= 2:
        weights[1] += 0.35
    elif congestion == 1:
        weights[1] += 0.12
    weights /= weights.sum()
    return str(rng.choice(DELAY_REASONS, p=weights))


def _pick_compensation(delay_min: float, distance_km: int, hour: int, cancelled: int) -> str:
    block_hours = (distance_km / 760.0) + 0.35
    meal_threshold_min = 120 if block_hours <= 2.5 else (180 if block_hours <= 5 else 240)
    night_dep = hour >= 20 or hour < 3

    if cancelled:
        return "Alternate Flight or Full Refund + Meals"
    if delay_min > 1440 or (night_dep and delay_min > 360):
        return "Hotel Room + Transfer + Meals"
    if delay_min > 360:
        return "Meals + Alternate Flight / Full Refund"
    if delay_min >= meal_threshold_min:
        return "Complimentary Meals / Refreshments"
    if delay_min >= 45:
        return "Updates & Priority Assistance"
    return "None Required"


def generate_dataset(rows: int = 12000, seed: int = 42, output_path: Path | None = None) -> pd.DataFrame:
    """Generate a realistic domestic Indian aviation dataset for ML training and demos."""
    rng = np.random.default_rng(seed)
    airline_names = list(AIRLINES.keys())
    airline_probs = [AIRLINES[a]["weight"] for a in airline_names]
    records = []

    for i in range(rows):
        airline = str(rng.choice(airline_names, p=airline_probs))
        profile = AIRLINES[airline]
        origin, destination, distance = ROUTES[int(rng.integers(len(ROUTES)))]

        date = pd.Timestamp("2024-01-01") + pd.to_timedelta(int(rng.integers(730)), unit="D")
        day_of_week = int(date.day_of_week)
        month = int(date.month)
        hour = int(rng.integers(5, 23))

        # Seasonal weather realism: monsoon (Jun-Sep) & northern winter fog (Dec-Jan)
        if month in (6, 7, 8, 9):
            weather_probs = [0.48, 0.30, 0.15, 0.07]
        elif month in (12, 1) and (origin in ("DEL", "LKO", "JAI", "IXC", "CCU") or destination in ("DEL", "LKO", "JAI", "IXC", "CCU")):
            weather_probs = [0.48, 0.26, 0.16, 0.10]
        else:
            weather_probs = [0.76, 0.18, 0.05, 0.01]
        weather_severity = int(rng.choice([0, 1, 2, 3], p=weather_probs))

        hub_factor = HUB_CONGESTION.get(origin, 0.85)
        peak_hour = 1 if (7 <= hour <= 10 or 17 <= hour <= 21) else 0
        congestion_raw = rng.choice([0, 1, 2], p=[0.60, 0.29, 0.11])
        airport_congestion = int(min(2, congestion_raw + (1 if (hub_factor > 1.2 and peak_hour and rng.random() < 0.25) else 0)))

        # Delay generation with realistic Indian OTP & right-skewed severe disruption tail
        fog_penalty = 28 if (month in (12, 1) and origin == "DEL" and hour < 9 and weather_severity >= 2) else 0
        expected_delay = (
            profile["base"]
            + weather_severity * 19
            + airport_congestion * 10
            + peak_hour * 6
            + (4 if day_of_week >= 4 else 0)
            + fog_penalty
        )
        noise = rng.normal(0, 11)
        spike = rng.exponential(55) if rng.random() < (0.04 + 0.05 * weather_severity) else 0
        dep_delay = max(0.0, round(float(expected_delay + noise + spike), 1))

        cancel_prob = (
            profile["cancel"]
            + weather_severity * 0.015
            + airport_congestion * 0.006
            + (0.018 if month in (12, 1) and origin == "DEL" and weather_severity >= 2 else 0.0)
        )
        cancelled = int(rng.random() < cancel_prob)
        if cancelled:
            dep_delay = max(dep_delay, round(float(rng.uniform(180, 420)), 1))

        arr_delay = max(0.0, round(float(dep_delay + rng.normal(0, 6)), 1))
        delayed_status = int(cancelled == 0 and dep_delay >= 30)

        # Fare realism: distance + airline tier + weekend/peak/month demand
        base_fare = 2200 + distance * 2.45
        demand_mult = (
            1.14 if month in (10, 11, 12, 5) else 0.98
        ) * (1.08 if day_of_week in (4, 5, 6) else 0.97) * (1.06 if peak_hour else 0.96)
        fare = int(round(base_fare * profile["price"] * demand_mult * rng.uniform(0.84, 1.28) / 50) * 50)

        delay_reason = _pick_delay_reason(dep_delay, weather_severity, airport_congestion, cancelled, rng)
        compensation = _pick_compensation(dep_delay, distance, hour, cancelled)
        hist_route_delay = max(5.0, round(float(profile["base"] + (hub_factor - 1) * 10 + rng.normal(0, 6)), 1))

        rating = profile["rating"] - (0.35 if dep_delay >= 60 else (0.15 if dep_delay >= 30 else 0)) - (0.6 if cancelled else 0)
        rating = round(float(min(5.0, max(1.0, rating + rng.normal(0, 0.35)))), 1)

        records.append({
            "flight_id": f"FS{i + 1:05d}",
            "date": date.strftime("%Y-%m-%d"),
            "airline": airline,
            "flight_number": f"{profile['code']}{rng.integers(101, 999)}",
            "aircraft_type": str(rng.choice(profile["fleet"])),
            "origin": origin,
            "destination": destination,
            "route": f"{origin}-{destination}",
            "scheduled_hour": hour,
            "distance_km": distance,
            "weather_severity": weather_severity,
            "airport_congestion": airport_congestion,
            "day_of_week": day_of_week,
            "month": month,
            "departure_delay_min": dep_delay,
            "arrival_delay_min": arr_delay,
            "cancelled": cancelled,
            "delayed_status": delayed_status,
            "delay_reason": delay_reason,
            "compensation_provided": compensation,
            "meal_provided": int("Meal" in compensation),
            "hotel_provided": int("Hotel" in compensation),
            "refund_offered": int("Refund" in compensation),
            "passenger_rating": rating,
            "ticket_price": fare,
            "historical_route_delay_min": hist_route_delay,
        })

    df = pd.DataFrame(records)
    target = Path(output_path) if output_path else DEFAULT_DATASET
    df.to_csv(target, index=False)
    return df


def load_dataset(path: str | Path | None = None) -> pd.DataFrame:
    """Load and standardize any flight CSV (synthetic or real-world upload)."""
    source = Path(path) if path else DEFAULT_DATASET
    if not source.exists():
        raise FileNotFoundError(f"Dataset not found: {source}. Run `python dataset.py` first.")

    df = pd.read_csv(source)
    return clean_dataset(df)


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize column names, types, and fill missing optional columns."""
    df = df.copy()
    df.columns = [str(c).strip().lower().replace(" ", "_").replace("-", "_") for c in df.columns]

    aliases = {
        "carrier": "airline", "unique_carrier": "airline", "op_carrier": "airline",
        "airline_name": "airline", "operator": "airline",
        "source": "origin", "departure_airport": "origin", "from": "origin", "src": "origin",
        "source_city": "origin", "dep_airport": "origin",
        "arrival_airport": "destination", "to": "destination", "dest": "destination",
        "destination_city": "destination", "arr_airport": "destination",
        "departure_delay": "departure_delay_min", "dep_delay": "departure_delay_min",
        "delay_min": "departure_delay_min", "depdelay": "departure_delay_min",
        "arrival_delay": "arrival_delay_min", "arr_delay": "arrival_delay_min",
        "arrdelay": "arrival_delay_min",
        "price": "ticket_price", "fare": "ticket_price", "cost": "ticket_price",
        "cancelled_status": "cancelled", "is_cancelled": "cancelled", "canceled": "cancelled",
        "delay_status": "delayed_status", "is_delayed": "delayed_status",
        "distance": "distance_km", "hour": "scheduled_hour", "dep_hour": "scheduled_hour",
        "rating": "passenger_rating",
    }
    df = df.rename(columns={k: v for k, v in aliases.items() if k in df.columns and v not in df.columns})

    required = {"airline", "origin", "destination", "departure_delay_min"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    df["airline"] = df["airline"].astype(str).str.strip()
    df["origin"] = df["origin"].astype(str).str.strip().str.upper()
    df["destination"] = df["destination"].astype(str).str.strip().str.upper()
    df["route"] = df["origin"] + "-" + df["destination"]

    for col in ("departure_delay_min", "arrival_delay_min", "ticket_price", "cancelled",
                "delayed_status", "scheduled_hour", "distance_km", "weather_severity",
                "airport_congestion", "day_of_week", "month", "passenger_rating",
                "historical_route_delay_min"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["airline", "origin", "destination", "departure_delay_min"]).drop_duplicates()
    df["departure_delay_min"] = df["departure_delay_min"].clip(lower=0)

    if "arrival_delay_min" not in df.columns:
        df["arrival_delay_min"] = df["departure_delay_min"]
    else:
        df["arrival_delay_min"] = df["arrival_delay_min"].fillna(df["departure_delay_min"]).clip(lower=0)

    if "cancelled" not in df.columns:
        df["cancelled"] = 0
    df["cancelled"] = df["cancelled"].fillna(0).astype(int).clip(0, 1)

    if "delayed_status" not in df.columns:
        df["delayed_status"] = ((df["cancelled"] == 0) & (df["departure_delay_min"] >= 30)).astype(int)
    df["delayed_status"] = df["delayed_status"].fillna((df["departure_delay_min"] >= 30).astype(int)).astype(int).clip(0, 1)

    if "scheduled_hour" not in df.columns:
        df["scheduled_hour"] = 12
    df["scheduled_hour"] = df["scheduled_hour"].fillna(12).astype(int).clip(0, 23)

    if "distance_km" not in df.columns:
        df["distance_km"] = [haversine_km(o, d) for o, d in zip(df["origin"], df["destination"])]
    df["distance_km"] = df["distance_km"].fillna(1150)

    if "weather_severity" not in df.columns:
        df["weather_severity"] = 0
    df["weather_severity"] = df["weather_severity"].fillna(0).astype(int).clip(0, 3)

    if "airport_congestion" not in df.columns:
        df["airport_congestion"] = 1
    df["airport_congestion"] = df["airport_congestion"].fillna(1).astype(int).clip(0, 2)

    if "day_of_week" not in df.columns:
        df["day_of_week"] = 2
    df["day_of_week"] = df["day_of_week"].fillna(2).astype(int).clip(0, 6)

    if "month" not in df.columns:
        df["month"] = 6
    df["month"] = df["month"].fillna(6).astype(int).clip(1, 12)

    if "ticket_price" not in df.columns:
        df["ticket_price"] = (2200 + df["distance_km"] * 2.4).round(-2)
    df["ticket_price"] = df["ticket_price"].fillna(df["ticket_price"].median() if df["ticket_price"].notna().any() else 5500)

    if "passenger_rating" not in df.columns:
        df["passenger_rating"] = 4.0
    df["passenger_rating"] = df["passenger_rating"].fillna(4.0).clip(1.0, 5.0)

    if "historical_route_delay_min" not in df.columns:
        route_means = df.groupby("route")["departure_delay_min"].transform("mean")
        df["historical_route_delay_min"] = route_means.fillna(df["departure_delay_min"].mean())
    else:
        df["historical_route_delay_min"] = df["historical_route_delay_min"].fillna(df["departure_delay_min"].mean())

    if "delay_reason" not in df.columns:
        df["delay_reason"] = np.where(df["departure_delay_min"] >= 30, "Unspecified Delay", "None (On Time)")

    if "compensation_provided" not in df.columns:
        df["compensation_provided"] = [
            _pick_compensation(float(d), int(dist), int(h), int(c))
            for d, dist, h, c in zip(df["departure_delay_min"], df["distance_km"], df["scheduled_hour"], df["cancelled"])
        ]

    return df.reset_index(drop=True)


def engineer_airline_features(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate cleaned flight records into airline-level reliability metrics."""
    features = df.groupby("airline", as_index=False).agg(
        average_departure_delay=("departure_delay_min", "mean"),
        average_arrival_delay=("arrival_delay_min", "mean"),
        median_delay=("departure_delay_min", "median"),
        p90_delay=("departure_delay_min", lambda s: float(np.percentile(s, 90))),
        delay_frequency=("delayed_status", "mean"),
        cancellation_rate=("cancelled", "mean"),
        average_price=("ticket_price", "mean"),
        passenger_rating=("passenger_rating", "mean"),
        flight_count=("airline", "size"),
    )
    features["delay_frequency"] = (features["delay_frequency"] * 100).round(2)
    features["cancellation_rate"] = (features["cancellation_rate"] * 100).round(2)
    features["on_time_rate"] = (100 - features["delay_frequency"] - features["cancellation_rate"]).clip(0, 100).round(2)
    return features.fillna(0)


def load_airports() -> pd.DataFrame:
    """Load airport directory CSV."""
    if not AIRPORTS_FILE.exists():
        return pd.DataFrame(columns=["code", "city", "state", "country", "airport_name"])
    airports = pd.read_csv(AIRPORTS_FILE, dtype=str).fillna("")
    airports["code"] = airports["code"].str.strip().str.upper()
    airports["city"] = airports["city"].str.strip()
    airports["airport_name"] = airports["airport_name"].str.strip()
    airports = airports[airports["code"] != ""].drop_duplicates(subset=["code"])
    return airports.sort_values(["city", "code"]).reset_index(drop=True)


def fetch_online_dataset(rows: int = 12000, seed: int = 42, output_path: Path | None = None) -> pd.DataFrame:
    """Fetch real Indian airports & routes from OpenFlights and real historical weather from Open-Meteo.

    No API key required. Flight delays & fares remain transparently modeled on DGCA-aligned carrier profiles
    grounded in real routes, real great-circle distances, and real archived weather conditions.
    """
    import io
    import requests

    print("Fetching real Indian airports from OpenFlights...")
    ap_resp = requests.get("https://raw.githubusercontent.com/jpatokal/openflights/master/data/airports.dat", timeout=20)
    ap_resp.raise_for_status()
    ap_cols = ["id", "airport_name", "city", "country_name", "code", "icao", "latitude", "longitude", "alt", "tz", "dst", "tz_db", "type", "source"]
    ap_df = pd.read_csv(io.StringIO(ap_resp.text), header=None, names=ap_cols, na_values=["\\N"])
    in_ap = ap_df[(ap_df["country_name"] == "India") & ap_df["code"].notna() & (ap_df["code"].str.len() == 3)].copy()
    in_ap["code"] = in_ap["code"].str.strip().str.upper()
    in_ap["country"] = "IN"
    in_ap["state"] = in_ap["city"].fillna("")
    in_ap = in_ap.drop_duplicates(subset=["code"]).sort_values(["city", "code"])
    in_ap[["code", "city", "state", "country", "airport_name", "latitude", "longitude"]].to_csv(AIRPORTS_FILE, index=False)
    coord_map = {r["code"]: (float(r["latitude"]), float(r["longitude"])) for _, r in in_ap.iterrows()}
    print(f"  Saved {len(in_ap)} real Indian airports with lat/lon to {AIRPORTS_FILE.name}")

    print("Fetching real Indian domestic routes from OpenFlights...")
    rt_resp = requests.get("https://raw.githubusercontent.com/jpatokal/openflights/master/data/routes.dat", timeout=20)
    rt_resp.raise_for_status()
    rt_cols = ["airline_code", "airline_id", "origin", "origin_id", "destination", "dest_id", "codeshare", "stops", "equipment"]
    rt_df = pd.read_csv(io.StringIO(rt_resp.text), header=None, names=rt_cols, na_values=["\\N"])
    in_codes = set(coord_map.keys())
    in_routes = rt_df[rt_df["origin"].isin(in_codes) & rt_df["destination"].isin(in_codes) & (rt_df["stops"] == 0)].copy()
    code_to_airline = {
        "6E": "IndiGo", "AI": "Air India", "IX": "Air India Express",
        "SG": "SpiceJet", "UK": "Vistara", "QP": "Akasa Air",
    }
    in_routes["airline"] = in_routes["airline_code"].map(code_to_airline)
    valid_routes = in_routes.dropna(subset=["airline"]).drop_duplicates(subset=["airline", "origin", "destination"])
    route_pool = [(r["airline"], r["origin"], r["destination"]) for _, r in valid_routes.iterrows()]
    if not route_pool:
        route_pool = [(a, o, d) for a in AIRLINES for o, d, _ in ROUTES[:15]]
    print(f"  Loaded {len(route_pool)} real Indian domestic airline-route pairs")

    print("Fetching real historical daily weather (2024-2025) from Open-Meteo Archive API...")
    weather_cache: dict[tuple[str, str], int] = {}
    hubs = [c for c in ["DEL", "BOM", "BLR", "MAA", "HYD", "CCU", "COK", "AMD", "PNQ", "GOI"] if c in coord_map]
    for code in hubs:
        lat, lon = coord_map[code]
        try:
            wr = requests.get(
                "https://archive-api.open-meteo.com/v1/archive",
                params={
                    "latitude": lat, "longitude": lon,
                    "start_date": "2024-01-01", "end_date": "2025-12-31",
                    "daily": "weather_code,precipitation_sum,wind_speed_10m_max",
                    "timezone": "Asia/Kolkata",
                },
                timeout=20,
            )
            wr.raise_for_status()
            daily = wr.json().get("daily", {})
            dates = daily.get("time", [])
            codes = daily.get("weather_code", [])
            precips = daily.get("precipitation_sum", [])
            winds = daily.get("wind_speed_10m_max", [])
            for d_str, w_code, pr, wd in zip(dates, codes, precips, winds):
                wc = int(w_code or 0)
                p = float(pr or 0.0)
                w = float(wd or 0.0)
                if wc in (95, 96, 99, 65, 75, 82) or w >= 45 or p >= 25:
                    sev = 3
                elif wc in (45, 48, 63, 73, 81) or w >= 32 or p >= 8:
                    sev = 2
                elif wc in (2, 3, 51, 53, 55, 61, 71, 80) or w >= 20 or p >= 1:
                    sev = 1
                else:
                    sev = 0
                weather_cache[(code, d_str)] = sev
        except Exception as exc:
            print(f"  Warning: weather fetch skipped for {code}: {exc}")
    print(f"  Cached {len(weather_cache):,} real airport-day weather observations")

    rng = np.random.default_rng(seed)
    records = []
    for i in range(rows):
        airline, origin, destination = route_pool[int(rng.integers(len(route_pool)))]
        profile = AIRLINES[airline]
        c1, c2 = coord_map[origin], coord_map[destination]
        lat1, lon1, lat2, lon2 = map(np.radians, [c1[0], c1[1], c2[0], c2[1]])
        a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
        distance = max(150, int(round(6371 * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a)))))

        date = pd.Timestamp("2024-01-01") + pd.to_timedelta(int(rng.integers(730)), unit="D")
        date_str = date.strftime("%Y-%m-%d")
        day_of_week = int(date.day_of_week)
        month = int(date.month)
        hour = int(rng.integers(5, 23))

        # Use real Open-Meteo historical weather whenever available for origin/destination
        if (origin, date_str) in weather_cache:
            weather_severity = weather_cache[(origin, date_str)]
            weather_source = "open-meteo-archive"
        elif (destination, date_str) in weather_cache:
            weather_severity = weather_cache[(destination, date_str)]
            weather_source = "open-meteo-archive"
        else:
            weather_severity = int(rng.choice([0, 1, 2, 3], p=[0.62, 0.25, 0.10, 0.03]))
            weather_source = "seasonal-model"

        hub_factor = HUB_CONGESTION.get(origin, 0.85)
        peak_hour = 1 if (7 <= hour <= 10 or 17 <= hour <= 21) else 0
        congestion_raw = rng.choice([0, 1, 2], p=[0.58, 0.30, 0.12])
        airport_congestion = int(min(2, congestion_raw + (1 if (hub_factor > 1.2 and peak_hour and rng.random() < 0.25) else 0)))

        fog_penalty = 25 if (month in (12, 1) and origin == "DEL" and hour < 9 and weather_severity >= 2) else 0
        expected_delay = (
            profile["base"]
            + weather_severity * 18
            + airport_congestion * 10
            + peak_hour * 6
            + (4 if day_of_week >= 4 else 0)
            + fog_penalty
        )
        dep_delay = max(0.0, round(float(expected_delay + rng.normal(0, 11) + (rng.exponential(50) if rng.random() < (0.04 + 0.04 * weather_severity) else 0)), 1))
        cancel_prob = profile["cancel"] + weather_severity * 0.013 + airport_congestion * 0.005
        cancelled = int(rng.random() < cancel_prob)
        if cancelled:
            dep_delay = max(dep_delay, round(float(rng.uniform(180, 420)), 1))

        arr_delay = max(0.0, round(float(dep_delay + rng.normal(0, 6)), 1))
        delayed_status = int(cancelled == 0 and dep_delay >= 30)

        base_fare = 2200 + distance * 2.45
        demand_mult = (1.14 if month in (10, 11, 12, 5) else 0.98) * (1.08 if day_of_week in (4, 5, 6) else 0.97) * (1.06 if peak_hour else 0.96)
        fare = int(round(base_fare * profile["price"] * demand_mult * rng.uniform(0.84, 1.28) / 50) * 50)
        delay_reason = _pick_delay_reason(dep_delay, weather_severity, airport_congestion, cancelled, rng)
        compensation = _pick_compensation(dep_delay, distance, hour, cancelled)
        hist_route_delay = max(5.0, round(float(profile["base"] + (hub_factor - 1) * 10 + rng.normal(0, 6)), 1))
        rating = round(float(min(5.0, max(1.0, profile["rating"] - (0.35 if dep_delay >= 60 else (0.15 if dep_delay >= 30 else 0)) - (0.6 if cancelled else 0) + rng.normal(0, 0.35)))), 1)

        records.append({
            "flight_id": f"FS{i + 1:05d}",
            "date": date_str,
            "airline": airline,
            "flight_number": f"{profile['code']}{rng.integers(101, 999)}",
            "aircraft_type": str(rng.choice(profile["fleet"])),
            "origin": origin,
            "destination": destination,
            "route": f"{origin}-{destination}",
            "scheduled_hour": hour,
            "distance_km": distance,
            "weather_severity": weather_severity,
            "weather_source": weather_source,
            "airport_congestion": airport_congestion,
            "day_of_week": day_of_week,
            "month": month,
            "departure_delay_min": dep_delay,
            "arrival_delay_min": arr_delay,
            "cancelled": cancelled,
            "delayed_status": delayed_status,
            "delay_reason": delay_reason,
            "compensation_provided": compensation,
            "meal_provided": int("Meal" in compensation),
            "hotel_provided": int("Hotel" in compensation),
            "refund_offered": int("Refund" in compensation),
            "passenger_rating": rating,
            "ticket_price": fare,
            "historical_route_delay_min": hist_route_delay,
        })

    df = pd.DataFrame(records)
    target = Path(output_path) if output_path else DEFAULT_DATASET
    df.to_csv(target, index=False)
    real_wx_pct = (df["weather_source"] == "open-meteo-archive").mean() * 100
    print(f"Created real-grounded dataset: {target.name} ({len(df):,} rows, {real_wx_pct:.1f}% matched to real Open-Meteo archive weather).")
    return df


def main():
    parser = argparse.ArgumentParser(description="FlightSense dataset generator and cleaner")
    parser.add_argument("--input", help="Optional real-world CSV path to clean and validate")
    parser.add_argument("--fetch-online", action="store_true", help="Fetch real Indian airports/routes (OpenFlights) and historical weather (Open-Meteo)")
    parser.add_argument("--rows", type=int, default=12000, help="Number of rows to generate")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.input:
        df = load_dataset(args.input)
        df.to_csv(DEFAULT_DATASET, index=False)
        print(f"Cleaned external dataset saved to {DEFAULT_DATASET} ({len(df):,} rows).")
    elif args.fetch_online:
        df = fetch_online_dataset(rows=args.rows, seed=args.seed)
    else:
        df = generate_dataset(rows=args.rows, seed=args.seed)
        print(f"Generated realistic dataset: {DEFAULT_DATASET} ({len(df):,} rows).")

    features = engineer_airline_features(df)
    print("\nAirline summary:")
    print(features[["airline", "flight_count", "average_departure_delay", "on_time_rate", "cancellation_rate", "average_price"]].round(1).to_string(index=False))


if __name__ == "__main__":
    main()
