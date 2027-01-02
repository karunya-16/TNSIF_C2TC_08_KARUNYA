"""FlightSense — Complete AI/ML Flight Delay Prediction, Compensation & Travel Planner Dashboard."""

from __future__ import annotations

from pathlib import Path
import datetime as dt
import os
import subprocess
import sys

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import requests
import streamlit as st
import streamlit.components.v1 as components

from dataset import (
    AIRPORT_COORDS,
    DEFAULT_DATASET,
    REVIEWS_FILE,
    clean_dataset,
    engineer_airline_features,
    haversine_km,
    load_airports,
    load_dataset,
)
from google_travel import (
    GoogleTravelService,
    OpenRouteService,
    WeatherService,
    google_maps_embed_url,
    google_maps_route_url,
)
from main import (
    STARTING_WALLET_INR,
    authenticate_user,
    create_booking,
    get_user,
    init_db,
    list_user_bookings,
    policy_assistant,
    record_verified_review,
    register_user,
    reset_wallet,
    simulate_booking,
)

init_db()

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"

st.set_page_config(
    page_title="FlightSense — Flight Prediction & Travel Planner",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
.block-container { padding-top: 1.4rem; padding-bottom: 2.5rem; max-width: 1280px; }
.hero {
    background: linear-gradient(120deg, #0b1f3a 0%, #163e6c 55%, #1d5f8a 100%);
    color: #ffffff;
    border-radius: 18px;
    padding: 28px 34px;
    margin-bottom: 18px;
    box-shadow: 0 10px 28px rgba(11, 31, 58, 0.18);
}
.hero h1 { color: #ffffff; margin: 4px 0 6px 0; font-size: 2.1rem; }
.hero p { color: #dbeafe; margin: 0; font-size: 1.02rem; }
.hero-tag {
    display: inline-block;
    background: rgba(255,255,255,0.16);
    padding: 4px 12px;
    border-radius: 999px;
    font-size: 11px;
    letter-spacing: 1.4px;
    font-weight: 700;
}
.status-card {
    border-radius: 12px;
    padding: 13px 16px;
    margin: 7px 0;
    border-left: 5px solid #2563eb;
    background: #f0f6ff;
    color: #0f172a;
}
.status-card.ok { border-left-color: #16a34a; background: #f0fdf4; }
.status-card.warn { border-left-color: #d97706; background: #fffbeb; }
.status-card.info { border-left-color: #2563eb; background: #eff6ff; }
.badge {
    display: inline-block;
    padding: 2px 10px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
    margin-right: 6px;
}
.badge-low { background: #dcfce7; color: #166534; }
.badge-mod { background: #fef3c7; color: #92400e; }
.badge-high { background: #fee2e2; color: #991b1b; }
</style>
""",
    unsafe_allow_html=True,
)


def format_clock_minutes(minutes: float) -> str:
    minutes = int(round(minutes)) % (24 * 60)
    hour, minute = divmod(minutes, 60)
    period = "AM" if hour < 12 else "PM"
    display_hour = hour % 12 or 12
    return f"{display_hour}:{minute:02d} {period}"


def format_duration(minutes: float) -> str:
    minutes = max(0, int(round(minutes)))
    hours, mins = divmod(minutes, 60)
    if hours and mins:
        return f"{hours} hr {mins} min"
    if hours:
        return f"{hours} hr"
    return f"{mins} min"


def estimated_block_minutes(origin_code: str, destination_code: str) -> tuple[int, int]:
    dist = haversine_km(origin_code, destination_code)
    flying = round(dist / 760.0 * 60)
    return max(45, flying + 20), dist


@st.cache_data
def get_airports() -> pd.DataFrame:
    return load_airports()


def airport_select(label: str, default_code: str, key: str) -> str:
    airports = get_airports()
    if airports.empty:
        return st.text_input(label, value=default_code, key=key).strip().upper()
    options = airports.apply(lambda r: f"{r['city']} ({r['code']}) — {r['airport_name']}", axis=1).tolist()
    default_idx = 0
    for idx, row in airports.iterrows():
        if row["code"] == default_code:
            default_idx = int(idx)
            break
    chosen = st.selectbox(label, options, index=default_idx, key=key)
    return chosen.split("(", 1)[1].split(")", 1)[0] if "(" in chosen else default_code


@st.cache_data(show_spinner=False)
def load_cached_dataset(path_str: str, mtime: float) -> pd.DataFrame:
    return load_dataset(path_str)


@st.cache_resource
def load_model_bundle(mtime: float) -> dict | None:
    req = [
        "kmeans_model.joblib",
        "scaler.joblib",
        "delay_classifier.joblib",
        "delay_duration.joblib",
        "airline_clusters.csv",
        "training_summary.joblib",
    ]
    if any(not (MODEL_DIR / name).exists() for name in req):
        return None
    return {
        "classifier": joblib.load(MODEL_DIR / "delay_classifier.joblib"),
        "regressor": joblib.load(MODEL_DIR / "delay_duration.joblib"),
        "clusters": pd.read_csv(MODEL_DIR / "airline_clusters.csv"),
        "summary": joblib.load(MODEL_DIR / "training_summary.joblib"),
    }


def load_reviews() -> pd.DataFrame:
    cols = ["date", "name", "airline", "route", "rating", "delay_minutes", "compensation_received", "comment"]
    if REVIEWS_FILE.exists():
        try:
            return pd.read_csv(REVIEWS_FILE)
        except Exception:
            pass
    return pd.DataFrame(columns=cols)


def save_review(entry: dict) -> None:
    df = load_reviews()
    df = pd.concat([pd.DataFrame([entry]), df], ignore_index=True)
    df.to_csv(REVIEWS_FILE, index=False)


SEVERITY_LABELS = {0: "Clear", 1: "Mild", 2: "Moderate", 3: "Severe"}
SEVERITY_ICONS = {0: "☀️", 1: "⛅", 2: "🌧️", 3: "⛈️"}


def get_airport_coords(code: str) -> tuple[float, float] | None:
    coords = AIRPORT_COORDS.get(code)
    if coords is not None:
        return coords
    ap_df = get_airports()
    ap_row = ap_df[ap_df["code"] == code]
    if not ap_row.empty and "latitude" in ap_row.columns and "longitude" in ap_row.columns:
        try:
            return (float(ap_row.iloc[0]["latitude"]), float(ap_row.iloc[0]["longitude"]))
        except (ValueError, TypeError):
            return None
    return None


@st.cache_data(ttl=600, show_spinner=False)
def fetch_current_airport_weather(code: str) -> dict:
    coords = get_airport_coords(code)
    if not coords:
        return {"status": "NO_COORDS", "weather_severity": 1}
    return WeatherService().get_current_weather(coords[0], coords[1])


@st.cache_data(ttl=600, show_spinner=False)
def fetch_scheduled_airport_weather(code: str, date_str: str, hour: int) -> dict:
    coords = get_airport_coords(code)
    if not coords:
        return {"status": "NO_COORDS", "weather_severity": 1}
    return WeatherService().get_weather_for_datetime(coords[0], coords[1], date_str, int(hour))


def render_weather_card(title: str, code: str, current_wx: dict, sched_wx: dict) -> None:
    with st.container(border=True):
        st.markdown(f"**{title}: `{code}`**")
        if sched_wx.get("status") == "OK":
            sev = int(sched_wx.get("weather_severity", 0))
            icon = SEVERITY_ICONS.get(sev, "🌤️")
            sev_txt = SEVERITY_LABELS.get(sev, "Unknown")
            st.markdown(
                f"{icon} **{sched_wx['condition']}** — `{sched_wx.get('source', 'Open-Meteo')}`  \n"
                f"Selected time: `{sched_wx.get('target_label', '')}` • Weather Severity: **{sev}/3 ({sev_txt})**"
            )
            wc1, wc2, wc3, wc4 = st.columns(4)
            wc1.metric("Temp", f"{sched_wx.get('temperature_c', '—')}°C")
            wc2.metric("Wind", f"{sched_wx.get('wind_kmh', '—')} km/h")
            wc3.metric("Rain", f"{sched_wx.get('precipitation_mm', '—')} mm")
            wc4.metric("Visibility", f"{sched_wx.get('visibility_km', '—')} km")
        else:
            st.caption("Scheduled weather unavailable (offline or airport coordinates missing).")

        if current_wx.get("status") == "OK":
            c_sev = int(current_wx.get("weather_severity", 0))
            st.caption(
                f"Live now at `{code}`: {SEVERITY_ICONS.get(c_sev, '🌤️')} {current_wx['condition']} • "
                f"{current_wx.get('temperature_c', '—')}°C • Humidity {current_wx.get('humidity_pct', '—')}% • "
                f"Clouds {current_wx.get('cloud_cover_pct', '—')}% • Wind {current_wx.get('wind_kmh', '—')} km/h"
            )


@st.cache_data(ttl=600, show_spinner=False)
def fetch_default_osm_routes(origin_addr: str, dest_addr: str) -> dict:
    """Auto-load free Cab/Car, Bike, and Walk estimates from OpenStreetMap (Nominatim + OSRM)."""
    osm = OpenRouteService()
    st_loc = osm.geocode(origin_addr)
    en_loc = osm.geocode(dest_addr)
    if st_loc.get("status") != "OK" or en_loc.get("status") != "OK":
        return {"status": "GEOCODE_FAIL", "modes": [], "dest_loc": None}
    modes = []
    for label, rmode, note in [
        ("🚕 Cab / Car", "driving", "Door-to-door road route"),
        ("🚲 Bike", "bicycling", "Short local distance"),
        ("🚶 Walk", "walking", "Nearby stops only"),
    ]:
        rr = osm.route(st_loc, en_loc, rmode)
        if rr.get("status") == "OK" and rr.get("routes"):
            rt = rr["routes"][0]
            modes.append({
                "label": label,
                "mode": rmode,
                "distance": rt["distance_text"],
                "duration": rt["duration_text"],
                "note": note,
                "steps": rt.get("steps", []),
            })
    return {"status": "OK", "modes": modes, "dest_loc": en_loc}


@st.cache_data(ttl=600, show_spinner=False)
def fetch_osm_hotels(city_name: str) -> list[dict]:
    osm = OpenRouteService()
    geo = osm.geocode(f"{city_name}, India")
    if geo.get("status") != "OK":
        return []
    ov = osm.nearby_places(geo["latitude"], geo["longitude"], category="hotel", radius_m=8000, limit=5)
    return ov.get("places", []) if ov.get("status") == "OK" else []


def predict_flight_delay(
    bundle: dict,
    airline: str,
    origin: str,
    destination: str,
    hour: int,
    weather: int,
    congestion: int,
    date: dt.date,
    hist_route_delay: float,
) -> tuple[float, int]:
    payload = pd.DataFrame([{
        "airline": airline,
        "origin": origin,
        "destination": destination,
        "scheduled_hour": int(hour),
        "distance_km": haversine_km(origin, destination),
        "weather_severity": int(weather),
        "airport_congestion": int(congestion),
        "day_of_week": int(date.weekday()),
        "month": int(date.month),
        "historical_route_delay_min": float(hist_route_delay),
    }])
    proba = bundle["classifier"].predict_proba(payload)[0]
    prob = float(proba[1]) if len(proba) > 1 else 0.0
    delay_min = max(0, int(round(float(bundle["regressor"].predict(payload)[0]))))
    return prob, delay_min


# Initialize session state
if "saved_trips" not in st.session_state:
    st.session_state.saved_trips = []
if "live_weather" not in st.session_state:
    st.session_state.live_weather = None
if "user_id" not in st.session_state:
    st.session_state.user_id = None
if "search_ready" not in st.session_state:
    st.session_state.search_ready = False
if "checkout_flight" not in st.session_state:
    st.session_state.checkout_flight = None

current_user = get_user(st.session_state.user_id) if st.session_state.user_id else None
if st.session_state.user_id and current_user is None:
    st.session_state.user_id = None

# Hero banner
st.markdown(
    """
<div class="hero">
  <span class="hero-tag">AI-POWERED AVIATION DECISION SUPPORT</span>
  <h1>FlightSense ✈️</h1>
  <p>Multi-model flight delay prediction, live airport weather risk, DGCA & international passenger compensation guide, onward travel planner, and community reviews.</p>
</div>
""",
    unsafe_allow_html=True,
)

# Sidebar controls
with st.sidebar:
    st.header("Traveller Account")
    if current_user:
        st.success(f"👤 **{current_user['full_name']}** (`@{current_user['username']}`)")
        st.metric("💰 Travel Wallet", f"₹{current_user['wallet_balance']:,.0f}")
        w1, w2 = st.columns(2)
        with w1:
            if st.button("Reset ₹1L", use_container_width=True, help="Reset demo wallet balance to ₹1,00,000"):
                reset_wallet(current_user["id"], STARTING_WALLET_INR)
                st.toast("Wallet reset to ₹1,00,000!")
                st.rerun()
        with w2:
            if st.button("Logout", use_container_width=True):
                st.session_state.user_id = None
                st.rerun()
    else:
        st.info("Sign in or register in the **Bookings & Simulator** tab to get **₹1,00,000** demo travel credit!")
    st.divider()
    st.header("Control Panel")
    uploaded = st.file_uploader("Upload real flight CSV", type=["csv"], help="Supports Kaggle, BTS, DGCA or custom CSVs.")
    data_source_label = "Default dataset"

    if uploaded is not None:
        try:
            raw_df = pd.read_csv(uploaded)
            data = clean_dataset(raw_df)
            data_source_label = f"Uploaded: {uploaded.name}"
            st.success(f"Loaded {len(data):,} cleaned records.")
        except Exception as exc:
            st.error(f"Could not parse CSV: {exc}")
            data = None
    elif DEFAULT_DATASET.exists():
        data = load_cached_dataset(str(DEFAULT_DATASET), DEFAULT_DATASET.stat().st_mtime)
        data_source_label = "flightsense_dataset.csv"
    else:
        data = None
        st.warning("Dataset missing. Click **Generate dataset** below.")

    col_a, col_b = st.columns(2)
    with col_a:
        if st.button("Regenerate data", use_container_width=True):
            with st.spinner("Generating realistic dataset..."):
                subprocess.run([sys.executable, str(BASE_DIR / "dataset.py")], cwd=str(BASE_DIR), check=True)
            st.cache_data.clear()
            st.success("Dataset ready!")
            st.rerun()
    with col_b:
        if st.button("Train models", type="primary", use_container_width=True):
            if data is not None:
                data.to_csv(DEFAULT_DATASET, index=False)
            with st.spinner("Training & comparing ML models..."):
                subprocess.run([sys.executable, str(BASE_DIR / "train.py")], cwd=str(BASE_DIR), check=True)
            st.cache_data.clear()
            st.cache_resource.clear()
            st.success("Models trained!")
            st.rerun()

    st.divider()
    st.subheader("Optional Travel API Key")
    google_key = st.text_input(
        "Google Maps API key",
        value=os.getenv("GOOGLE_MAPS_API_KEY", ""),
        type="password",
        help="Optional. Without a key, FlightSense uses free OpenStreetMap, OSRM, Overpass & Open-Meteo APIs.",
    )
    if google_key:
        st.caption("Google Maps live traffic, transit & Places enabled.")
    else:
        st.caption("Using free key-less APIs: Open-Meteo Weather, OpenStreetMap, OSRM & Overpass.")

    if st.session_state.saved_trips:
        st.divider()
        st.subheader(f"Saved Journeys ({len(st.session_state.saved_trips)})")
        for idx, t in enumerate(st.session_state.saved_trips[-5:]):
            st.caption(f"• {t['airline']} ({t['route']}) — ₹{t['fare']:,.0f} • Risk {t['prob']:.0%}")
        if st.button("Clear saved", use_container_width=True):
            st.session_state.saved_trips = []
            st.rerun()

if data is None:
    st.stop()

summary_path = MODEL_DIR / "training_summary.joblib"
bundle = load_model_bundle(summary_path.stat().st_mtime) if summary_path.exists() else None
if bundle is None:
    st.warning("ML models are not trained yet. Click **Train models** in the sidebar to run the multi-model training pipeline.")

profiles = engineer_airline_features(data)
if bundle is not None:
    clusters = bundle["clusters"][["airline", "cluster_id", "cluster_label"]]
    airline_table = profiles.merge(clusters, on="airline", how="left")
else:
    airline_table = profiles.assign(cluster_id=0, cluster_label="Untrained")

tabs = st.tabs([
    "📊 Overview & Analytics",
    "✈️ Flight Search & Prediction",
    "🎫 Bookings & Simulator",
    "🛡️ Compensation & Rights",
    "🗺️ Travel Planner",
    "💬 Passenger Reviews",
    "🧠 Model Performance",
])

# ---------------------------------------------------------------------------
# TAB 1: Overview & Analytics
# ---------------------------------------------------------------------------
with tabs[0]:
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Flight Records", f"{len(data):,}")
    c2.metric("Airlines", f"{data['airline'].nunique()}")
    c3.metric("On-Time Rate", f"{(100 - data['delayed_status'].mean()*100 - data['cancelled'].mean()*100):.1f}%")
    c4.metric("Average Delay", f"{data['departure_delay_min'].mean():.1f} min")
    c5.metric("Cancellation Rate", f"{data['cancelled'].mean()*100:.2f}%")
    st.caption(f"Active data source: `{data_source_label}` • Delay threshold: ≥ 30 min")

    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("Airline Reliability vs Fare")
        fig = px.scatter(
            airline_table,
            x="average_departure_delay",
            y="average_price",
            size="flight_count",
            color="cluster_label",
            text="airline",
            color_discrete_map={"Low Delay": "#16a34a", "Medium Delay": "#d97706", "High Delay": "#dc2626"},
            labels={
                "average_departure_delay": "Average Departure Delay (min)",
                "average_price": "Average Fare (₹)",
                "cluster_label": "Performance Cluster",
            },
        )
        fig.update_traces(textposition="top center")
        fig.update_layout(height=360, margin=dict(t=20, b=20, l=20, r=20))
        st.plotly_chart(fig, use_container_width=True)

    with col_right:
        st.subheader("Best Time to Fly (Delay by Hour)")
        hourly = data[data["cancelled"] == 0].groupby("scheduled_hour", as_index=False).agg(
            avg_delay=("departure_delay_min", "mean"),
            delay_rate=("delayed_status", lambda s: s.mean() * 100),
        )
        fig_hr = px.area(
            hourly,
            x="scheduled_hour",
            y="avg_delay",
            markers=True,
            labels={"scheduled_hour": "Scheduled Departure Hour (24h)", "avg_delay": "Avg Delay (min)"},
            color_discrete_sequence=["#2563eb"],
        )
        fig_hr.update_layout(height=360, margin=dict(t=20, b=20, l=20, r=20))
        st.plotly_chart(fig_hr, use_container_width=True)

    st.subheader("Airline Performance Cluster Summary")
    disp = airline_table[[
        "airline", "cluster_label", "flight_count", "average_departure_delay",
        "median_delay", "p90_delay", "on_time_rate", "delay_frequency",
        "cancellation_rate", "average_price", "passenger_rating",
    ]].sort_values("average_departure_delay").copy()
    st.dataframe(
        disp.style.format({
            "average_departure_delay": "{:.1f} min",
            "median_delay": "{:.1f} min",
            "p90_delay": "{:.1f} min",
            "on_time_rate": "{:.1f}%",
            "delay_frequency": "{:.1f}%",
            "cancellation_rate": "{:.2f}%",
            "average_price": "₹{:,.0f}",
            "passenger_rating": "{:.1f}/5",
        }),
        use_container_width=True,
        hide_index=True,
    )

# ---------------------------------------------------------------------------
# TAB 2: Flight Search & Delay Prediction
# ---------------------------------------------------------------------------
with tabs[1]:
    st.subheader("Plan & Predict Your Flight")
    s1, s2, s3 = st.columns(3)
    with s1:
        origin = airport_select("Departure Airport", "MAA", "search_origin")
        destination = airport_select("Arrival Airport", "DEL", "search_destination")
        travel_date = st.date_input("Departure Date", dt.date.today() + dt.timedelta(days=1))
    with s2:
        dep_time = st.time_input("Scheduled Departure Time", dt.time(18, 30))
        budget = st.number_input("Max Budget per Passenger (₹)", min_value=1500, max_value=100000, value=9500, step=500)
        passengers = st.number_input("Passengers", min_value=1, max_value=9, value=1)
    with s3:
        preference = st.selectbox("Ranking Priority", ["Balanced", "Lowest budget", "Highest reliability", "Passenger rating"])
        travel_class = st.selectbox("Cabin Class", ["Economy", "Premium Economy", "Business"])
        congestion = st.slider("Expected Airport Congestion", 0, 2, 1, help="0 = Low, 1 = Moderate, 2 = Heavy peak")

    # Auto-fetch online weather immediately when Departure, Arrival, Date or Time changes
    block_min_preview, _ = estimated_block_minutes(origin, destination)
    dep_dt_preview = dt.datetime.combine(travel_date, dep_time)
    est_arr_dt_preview = dep_dt_preview + dt.timedelta(minutes=block_min_preview)

    origin_live_wx = fetch_current_airport_weather(origin)
    dest_live_wx = fetch_current_airport_weather(destination)
    origin_sched_wx = fetch_scheduled_airport_weather(origin, travel_date.isoformat(), dep_time.hour)
    dest_sched_wx = fetch_scheduled_airport_weather(destination, est_arr_dt_preview.date().isoformat(), est_arr_dt_preview.hour)

    st.markdown("#### Live & Scheduled Airport Weather (Auto-fetched from Open-Meteo)")
    wx_left, wx_right = st.columns(2)
    with wx_left:
        render_weather_card("Departure Weather", origin, origin_live_wx, origin_sched_wx)
    with wx_right:
        render_weather_card("Arrival Weather", destination, dest_live_wx, dest_sched_wx)

    orig_sev = int(origin_sched_wx.get("weather_severity", 1)) if origin_sched_wx.get("status") == "OK" else 1
    dest_sev = int(dest_sched_wx.get("weather_severity", 1)) if dest_sched_wx.get("status") == "OK" else 1
    auto_weather_sev = max(orig_sev, dest_sev)

    weather = st.slider(
        f"Weather Severity used for Prediction (auto-detected: {auto_weather_sev}/3 — {SEVERITY_LABELS.get(auto_weather_sev, 'Mild')})",
        0,
        3,
        auto_weather_sev,
        key=f"wx_slider_{origin}_{destination}_{travel_date.isoformat()}_{dep_time.hour}_{auto_weather_sev}",
        help="Automatically set to the worse of Departure or Arrival weather from Open-Meteo. Adjust manually for what-if scenarios.",
    )

    if origin == destination:
        st.warning("Please choose two different airports.")
    else:
        if st.button("🔍 Analyze Flights & Predict Delay", type="primary"):
            st.session_state.search_ready = True
            st.session_state.checkout_flight = None

    if origin != destination and st.session_state.search_ready:
        class_mult = {"Economy": 1.0, "Premium Economy": 1.35, "Business": 2.2}[travel_class]
        options = airline_table.copy()

        # Route-specific pricing when available
        route_fares = data[(data["origin"] == origin) & (data["destination"] == destination)].groupby("airline")["ticket_price"].mean()
        options["estimated_fare"] = options.apply(
            lambda r: float(route_fares.get(r["airline"], r["average_price"])) * class_mult,
            axis=1,
        )
        route_hist_map = data[(data["origin"] == origin) & (data["destination"] == destination)].groupby("airline")["departure_delay_min"].mean()

        preds = []
        clear_preds = []
        for _, row in options.iterrows():
            hist_delay = float(route_hist_map.get(row["airline"], row["average_departure_delay"]))
            if bundle is not None:
                prob, pred_min = predict_flight_delay(
                    bundle, row["airline"], origin, destination,
                    dep_time.hour, weather, congestion, travel_date, hist_delay,
                )
                _, clear_min = predict_flight_delay(
                    bundle, row["airline"], origin, destination,
                    dep_time.hour, 0, congestion, travel_date, hist_delay,
                )
            else:
                prob, pred_min = min(0.95, row["delay_frequency"] / 100), int(round(hist_delay))
                clear_min = pred_min
            preds.append((prob, pred_min))
            clear_preds.append(clear_min)

        options["delay_prob"] = [p[0] for p in preds]
        options["pred_delay_min"] = [p[1] for p in preds]
        options["weather_delta_min"] = [p[1] - c for p, c in zip(preds, clear_preds)]
        affordable = options[options["estimated_fare"] <= budget].copy()

        if affordable.empty:
            st.warning(f"No {travel_class} options within ₹{budget:,.0f}. Showing all airlines sorted by lowest fare.")
            affordable = options.sort_values("estimated_fare")
        else:
            if preference == "Lowest budget":
                affordable = affordable.sort_values("estimated_fare")
            elif preference == "Highest reliability":
                affordable = affordable.sort_values(["delay_prob", "pred_delay_min"])
            elif preference == "Passenger rating":
                affordable = affordable.sort_values("passenger_rating", ascending=False)
            else:
                f_norm = affordable["estimated_fare"] / max(affordable["estimated_fare"].max(), 1)
                d_norm = affordable["delay_prob"]
                r_norm = 1 - (affordable["passenger_rating"] / 5.0)
                affordable = affordable.assign(score=0.35 * f_norm + 0.45 * d_norm + 0.20 * r_norm).sort_values("score")

        block_min, dist_km = estimated_block_minutes(origin, destination)
        dep_min_total = dep_time.hour * 60 + dep_time.minute
        sched_arr_min = dep_min_total + block_min

        # Weather-based prediction summary banner on results page
        orig_cond = origin_sched_wx.get("condition", "Unavailable") if origin_sched_wx.get("status") == "OK" else "Unavailable"
        dest_cond = dest_sched_wx.get("condition", "Unavailable") if dest_sched_wx.get("status") == "OK" else "Unavailable"
        sev_name = SEVERITY_LABELS.get(weather, "Mild")
        sev_icon = SEVERITY_ICONS.get(weather, "🌤️")
        avg_wx_delta = int(round(affordable["weather_delta_min"].mean()))
        st.markdown(
            f"<div class='status-card {'warn' if weather >= 2 else 'info'}'>"
            f"<b>{sev_icon} Weather-Based Prediction Summary (Online Source: Open-Meteo)</b><br>"
            f"• <b>Departure ({origin})</b> on <code>{travel_date.isoformat()} {dep_time.strftime('%H:%M')}</code>: <b>{orig_cond}</b> (Severity {orig_sev}/3)<br>"
            f"• <b>Arrival ({destination})</b> est. <code>{est_arr_dt_preview.strftime('%Y-%m-%d %H:%M')}</code>: <b>{dest_cond}</b> (Severity {dest_sev}/3)<br>"
            f"• <b>Active Model Weather Input:</b> Severity <b>{weather}/3 ({sev_name})</b> — estimated weather impact: <b>{avg_wx_delta:+d} min</b> vs clear-sky baseline."
            f"</div>",
            unsafe_allow_html=True,
        )

        # Single essential chart: Weather Impact Curve for top-ranked airline
        top_air = affordable.iloc[0]["airline"]
        st.markdown(f"### Weather Impact on Predicted Delay (`{top_air}`)")
        top_hist = float(route_hist_map.get(top_air, affordable.iloc[0]["average_departure_delay"]))
        sens_rows = []
        for sv in (0, 1, 2, 3):
            if bundle is not None:
                sp, sm_min = predict_flight_delay(bundle, top_air, origin, destination, dep_time.hour, sv, congestion, travel_date, top_hist)
            else:
                sp, sm_min = min(0.95, (affordable.iloc[0]["delay_frequency"] / 100) + sv * 0.12), int(round(top_hist + sv * 18))
            sens_rows.append({"Weather": f"{sv}: {SEVERITY_LABELS[sv]}", "Delay (min)": sm_min, "Delay Risk (%)": round(sp * 100, 1)})
        sens_df = pd.DataFrame(sens_rows)
        fig_sens = px.bar(
            sens_df, x="Weather", y="Delay (min)", color="Delay Risk (%)",
            text="Delay (min)", color_continuous_scale="RdYlGn_r",
        )
        fig_sens.update_layout(height=280, margin=dict(t=15, b=15))
        st.plotly_chart(fig_sens, use_container_width=True)

        st.markdown(f"### Recommended Flights: `{origin}` → `{destination}` ({dist_km:,} km • Block time ~{format_duration(block_min)})")
        for _, row in affordable.iterrows():
            risk_label = "Low" if row["delay_prob"] < 0.35 else ("Moderate" if row["delay_prob"] < 0.65 else "High")
            badge_cls = "badge-low" if risk_label == "Low" else ("badge-mod" if risk_label == "Moderate" else "badge-high")
            pred_arr_min = sched_arr_min + row["pred_delay_min"]
            wx_delta = int(row["weather_delta_min"])
            wx_badge_txt = f"{SEVERITY_ICONS.get(weather, '🌤️')} {sev_name} ({wx_delta:+d} min vs clear)"

            sub_hist = data[(data["airline"] == row["airline"]) & (data["origin"] == origin) & (data["destination"] == destination)]
            if sub_hist.empty:
                sub_hist = data[data["airline"] == row["airline"]]
            n_total = len(sub_hist)
            n_del = int(sub_hist["delayed_status"].sum())
            n_can = int(sub_hist["cancelled"].sum())

            with st.container(border=True):
                h1, h2, h3, h4, h5 = st.columns([2.2, 1.1, 1.1, 1.1, 1.0])
                h1.markdown(
                    f"#### {row['airline']}\n"
                    f"<span class='badge {badge_cls}'>{risk_label} Delay Risk</span> "
                    f"<span style='color:#475569;font-size:13px'>Cluster: <b>{row['cluster_label']}</b> • {wx_badge_txt}</span>",
                    unsafe_allow_html=True,
                )
                h2.metric("Fare / pax", f"₹{row['estimated_fare']:,.0f}")
                h3.metric("Total fare", f"₹{row['estimated_fare'] * passengers:,.0f}")
                h4.metric("Delay Prob.", f"{row['delay_prob']:.0%}")
                h5.metric("Est. Delay", format_duration(row["pred_delay_min"]))

                t1, t2, t3, t4, t5 = st.columns(5)
                t1.caption(f"**Departure:** {format_clock_minutes(dep_min_total)}")
                t2.caption(f"**Sched. Arrival:** {format_clock_minutes(sched_arr_min)}")
                t3.caption(f"**Pred. Arrival:** {format_clock_minutes(pred_arr_min)}")
                t4.caption(f"**Rating:** ⭐ {row['passenger_rating']:.1f}/5")
                t5.caption(f"**History:** {n_total} recs | {n_del} delayed | {n_can} cancel")

                # Automatic care hint if predicted delay is significant
                if row["pred_delay_min"] >= 120:
                    block_cat = "short" if block_min <= 150 else ("medium" if block_min <= 300 else "long")
                    care = policy_assistant(row["pred_delay_min"] / 60.0, block_cat, dep_time.hour, True, "delay", row["estimated_fare"])
                    hints = []
                    if care["meal_eligible"]:
                        hints.append("Food/Refreshments")
                    if care["hotel_eligible"]:
                        hints.append("Hotel Room & Transfer")
                    if care["refund_eligible"]:
                        hints.append("Refund/Rebooking")
                    if hints:
                        st.warning(f"Disruption care note: If actual delay reaches this level, check eligibility for **{' + '.join(hints)}** in the Compensation tab.")

                b1, b2, b3 = st.columns([1.4, 1.1, 2.5])
                total_fare_pax = float(row["estimated_fare"] * passengers)
                dep_dt_obj = dt.datetime.combine(travel_date, dep_time)
                sched_arr_dt_obj = dep_dt_obj + dt.timedelta(minutes=block_min)
                pred_arr_dt_obj = sched_arr_dt_obj + dt.timedelta(minutes=int(row["pred_delay_min"]))
                wx_summary = f"{orig_cond} → {dest_cond} (Sev {weather}/3)"

                if b1.button(f"🎫 Book (₹{total_fare_pax:,.0f})", key=f"book_{row['airline']}_{origin}_{destination}", type="primary"):
                    st.session_state.checkout_flight = {
                        "airline": row["airline"],
                        "origin": origin,
                        "destination": destination,
                        "departure_dt": dep_dt_obj.isoformat(timespec="minutes"),
                        "scheduled_arrival_dt": sched_arr_dt_obj.isoformat(timespec="minutes"),
                        "predicted_delay_min": int(row["pred_delay_min"]),
                        "predicted_arrival_dt": pred_arr_dt_obj.isoformat(timespec="minutes"),
                        "weather_summary": wx_summary,
                        "travel_class": travel_class,
                        "passengers": int(passengers),
                        "base_fare": total_fare_pax,
                    }
                    st.rerun()

                if b2.button("Save journey", key=f"save_{row['airline']}_{origin}_{destination}"):
                    st.session_state.saved_trips.append({
                        "airline": row["airline"],
                        "route": f"{origin}-{destination}",
                        "fare": total_fare_pax,
                        "prob": row["delay_prob"],
                        "pred_delay": row["pred_delay_min"],
                        "date": str(travel_date),
                    })
                    st.toast(f"Saved {row['airline']} ({origin}→{destination})")
                b3.caption("🔒 Bookings are saved securely in our local website database (`flightsense.db`).")

        # Real Airline-Style Checkout Drawer when user clicks Book
        cf = st.session_state.checkout_flight
        if cf and cf["origin"] == origin and cf["destination"] == destination:
            st.divider()
            st.markdown(f"### 🧾 Complete Your Flight Booking — **{cf['airline']}** (`{cf['origin']}` → `{cf['destination']}`)")
            if not current_user:
                st.warning("Please login or register in the **🎫 Bookings & Simulator** tab first to pay with your **₹1,00,000** travel wallet!")
            else:
                fresh_ck = get_user(current_user["id"]) or current_user
                ck1, ck2 = st.columns([1.4, 1])
                with ck1:
                    st.markdown("#### Passenger & Contact Details")
                    p_name = st.text_input("Primary Passenger Full Name", value=fresh_ck["full_name"], key="ck_pname")
                    pc1, pc2, pc3 = st.columns(3)
                    p_age = pc1.number_input("Age", 1, 100, 26, key="ck_age")
                    p_gender = pc2.selectbox("Gender", ["Male", "Female", "Other"], key="ck_gender")
                    p_idtype = pc3.selectbox("Govt. ID", ["Aadhaar Card", "Passport", "PAN Card", "Driving Licence"], key="ck_idtype")
                    ct1, ct2 = st.columns(2)
                    p_phone = ct1.text_input("Mobile Number", value="+91 9876543210", key="ck_phone")
                    p_email = ct2.text_input("E-Ticket Email", value=fresh_ck["email"], key="ck_email")

                    st.markdown("#### Fare Type, Seat, Meal & Baggage Options")
                    fb1, fb2 = st.columns(2)
                    fare_bundle = fb1.selectbox(
                        "Fare Bundle",
                        [
                            "Saver (7kg Cabin + 15kg Check-in)",
                            "Flexi Plus (+₹750/pax — Free Date Change & Priority Check-in)",
                            "Super Comfort (+₹1,650/pax — Extra Legroom, Meal & Priority Boarding)",
                        ],
                        key="ck_bundle",
                    )
                    ins_opt = fb2.selectbox(
                        "Travel Insurance",
                        ["No Insurance (₹0)", "Delay & Baggage Protection (+₹249/pax)"],
                        key="ck_ins",
                    )
                    ad1, ad2, ad3 = st.columns(3)
                    seat_opt = ad1.selectbox("Seat Preference", ["Auto-Assign (Free)", "Window Seat (+₹250)", "Aisle Seat (+₹200)", "Extra Legroom (+₹550)"], key="ck_seat")
                    meal_opt = ad2.selectbox("In-Flight Meal", ["No Meal (₹0)", "Veg Meal (+₹350)", "Non-Veg Meal (+₹420)", "Spicy Biryani Combo (+₹490)", "Jain Meal (+₹350)"], key="ck_meal")
                    bag_opt = ad3.selectbox("Check-in Baggage", ["15 kg Included (₹0)", "25 kg Extra (+₹1,200)"], key="ck_bag")
                    sp1, sp2 = st.columns(2)
                    assist_opt = sp1.selectbox("Special Assistance", ["None", "Wheelchair Assistance", "Senior Citizen Priority", "Family / Infant Support"], key="ck_assist")
                    promo_code = sp2.text_input("Promo / Coupon Code (optional)", placeholder="Try FLIGHTSENSE10 or WELCOME500", key="ck_promo").strip().upper()

                bundle_fee = (750 if "Flexi Plus" in fare_bundle else (1650 if "Super Comfort" in fare_bundle else 0)) * cf["passengers"]
                ins_fee = (249 if "Protection" in ins_opt else 0) * cf["passengers"]
                seat_fee = {"Auto-Assign (Free)": 0, "Window Seat (+₹250)": 250, "Aisle Seat (+₹200)": 200, "Extra Legroom (+₹550)": 550}[seat_opt] * cf["passengers"]
                meal_fee = {"No Meal (₹0)": 0, "Veg Meal (+₹350)": 350, "Non-Veg Meal (+₹420)": 420, "Spicy Biryani Combo (+₹490)": 490, "Jain Meal (+₹350)": 350}[meal_opt] * cf["passengers"]
                bag_fee = {"15 kg Included (₹0)": 0, "25 kg Extra (+₹1,200)": 1200}[bag_opt] * cf["passengers"]
                base_fare = float(cf["base_fare"])
                discount = round(base_fare * 0.10) if promo_code == "FLIGHTSENSE10" else (500 if promo_code == "WELCOME500" else 0)
                taxes_gst = round((base_fare - discount) * 0.05)
                grand_total = max(0.0, base_fare - discount + taxes_gst + bundle_fee + ins_fee + seat_fee + meal_fee + bag_fee)

                with ck2:
                    with st.container(border=True):
                        st.markdown("#### 💳 Fare Breakdown & Local DB Payment")
                        st.write(f"**Route:** `{cf['origin']}` → `{cf['destination']}` ({cf['travel_class']} × {cf['passengers']})")
                        st.write(f"**Departure:** `{cf['departure_dt'].replace('T', ' ')}`")
                        st.write(f"**Base Fare:** ₹{base_fare:,.0f}")
                        if discount:
                            st.write(f"**Coupon ({promo_code}):** −₹{discount:,.0f}")
                        elif promo_code:
                            st.caption(f"Coupon `{promo_code}` not valid (try `FLIGHTSENSE10` or `WELCOME500`).")
                        st.write(f"**Taxes & GST (5%):** ₹{taxes_gst:,.0f}")
                        addons_total = bundle_fee + ins_fee + seat_fee + meal_fee + bag_fee
                        if addons_total:
                            st.write(f"**Bundle / Insurance / Add-ons:** ₹{addons_total:,.0f}")
                        st.divider()
                        st.metric("Total Payable", f"₹{grand_total:,.0f}")
                        st.caption(f"Wallet Balance: **₹{fresh_ck['wallet_balance']:,.0f}** → After booking: **₹{fresh_ck['wallet_balance'] - grand_total:,.0f}**")
                        st.caption("🔒 Stored locally in `flightsense.db` — no external payment or redirect.")

                        pay_c1, pay_c2 = st.columns(2)
                        if pay_c1.button("✅ Confirm & Save Booking", type="primary", use_container_width=True, key="ck_confirm"):
                            if not p_name.strip():
                                st.error("Passenger name is required.")
                            else:
                                meta_summary = (
                                    f"{cf['weather_summary']} | {fare_bundle.split(' (')[0]} | "
                                    f"{seat_opt.split(' (')[0]} | {meal_opt.split(' (')[0]} | "
                                    f"{bag_opt.split(' (')[0]} | {ins_opt.split(' (')[0]} | "
                                    f"Assist: {assist_opt} | {p_name} ({p_idtype})"
                                )
                                ok, msg, pnr = create_booking(
                                    user_id=fresh_ck["id"],
                                    airline=cf["airline"],
                                    origin=cf["origin"],
                                    destination=cf["destination"],
                                    departure_dt=cf["departure_dt"],
                                    scheduled_arrival_dt=cf["scheduled_arrival_dt"],
                                    predicted_delay_min=cf["predicted_delay_min"],
                                    predicted_arrival_dt=cf["predicted_arrival_dt"],
                                    weather_summary=meta_summary,
                                    travel_class=cf["travel_class"],
                                    passengers=cf["passengers"],
                                    fare_total=grand_total,
                                )
                                if ok:
                                    st.session_state.checkout_flight = None
                                    st.success(f"🎉 {msg} Open **🎫 Bookings & Simulator** to view & download your E-Ticket!")
                                    st.balloons()
                                else:
                                    st.error(msg)
                        if pay_c2.button("Cancel Checkout", use_container_width=True, key="ck_cancel"):
                            st.session_state.checkout_flight = None
                            st.rerun()

# ---------------------------------------------------------------------------
# TAB 3: Account, Login/Register, Bookings & Simulator
# ---------------------------------------------------------------------------
with tabs[2]:
    if not current_user:
        st.subheader("Traveller Login & Registration")
        st.info("🎁 Every newly registered traveller automatically receives **₹1,00,000 (1 Lakh Rupees)** in their simulated travel wallet to book flights, test disruption scenarios, and share verified post-journey reviews!")
        auth_col1, auth_col2 = st.columns(2)
        with auth_col1:
            st.markdown("#### 🔑 Login")
            with st.form("login_form"):
                l_id = st.text_input("Username or Email")
                l_pw = st.text_input("Password", type="password")
                if st.form_submit_button("Login", type="primary", use_container_width=True):
                    user = authenticate_user(l_id, l_pw)
                    if user:
                        st.session_state.user_id = user["id"]
                        st.success(f"Welcome back, {user['full_name']}!")
                        st.rerun()
                    else:
                        st.error("Invalid username/email or password.")
        with auth_col2:
            st.markdown("#### ✨ Register (Get ₹1,00,000 Credit)")
            with st.form("register_form"):
                r_user = st.text_input("Username", placeholder="e.g. arjun_fly")
                r_name = st.text_input("Full Name", placeholder="e.g. Arjun Kumar")
                r_email = st.text_input("Email", placeholder="e.g. arjun@example.com")
                r_pw = st.text_input("Password", type="password", placeholder="Min 4 characters")
                if st.form_submit_button("Create Account & Claim ₹1,00,000", type="primary", use_container_width=True):
                    ok, msg = register_user(r_user, r_name, r_email, r_pw)
                    if ok:
                        user = authenticate_user(r_user, r_pw)
                        st.session_state.user_id = user["id"]
                        st.success(msg)
                        st.balloons()
                        st.rerun()
                    else:
                        st.error(msg)
    else:
        fresh_user = get_user(current_user["id"]) or current_user
        bookings = list_user_bookings(fresh_user["id"])
        active_cnt = sum(1 for b in bookings if b["status"] == "Booked")
        done_cnt = sum(1 for b in bookings if b["status"] != "Booked")
        spent = sum(float(b["fare_paid"]) for b in bookings if b["status"] != "Cancelled (Refunded)")

        st.subheader(f"Welcome, {fresh_user['full_name']} (`@{fresh_user['username']}`)")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("💰 Wallet Balance", f"₹{fresh_user['wallet_balance']:,.0f}")
        k2.metric("🎫 Total Bookings", len(bookings))
        k3.metric("🛫 Upcoming", active_cnt)
        k4.metric("✅ Completed / Refunded", done_cnt)
        st.caption(f"Email: `{fresh_user['email']}` • Total spent (net of refunds): ₹{spent:,.0f} • Booked flights automatically complete once their predicted arrival time passes, or simulate immediately below!")

        if not bookings:
            st.info("You have no bookings yet. Go to **✈️ Flight Search & Prediction** to book a flight using your ₹1,00,000 wallet!")
        else:
            st.markdown("### My Bookings & E-Ticket Status")
            status_filter = st.radio(
                "Filter bookings by status",
                ["All", "Booked", "Completed", "Cancelled (Refunded)"],
                horizontal=True,
                key="bk_status_filter",
            )
            shown_bookings = bookings if status_filter == "All" else [b for b in bookings if b["status"] == status_filter]
            if not shown_bookings:
                st.info(f"No bookings with status **{status_filter}**.")

            ap_lookup = get_airports().set_index("code").to_dict("index") if not get_airports().empty else {}

            for bk in shown_bookings:
                orig_info = ap_lookup.get(bk["origin"], {})
                dest_info = ap_lookup.get(bk["destination"], {})
                orig_city = orig_info.get("city", bk["origin"])
                dest_city = dest_info.get("city", bk["destination"])
                orig_name = orig_info.get("airport_name", bk["origin"])
                dest_name = dest_info.get("airport_name", bk["destination"])
                per_pax = float(bk["fare_paid"]) / max(1, int(bk["passengers"]))

                # Status color & progress bar
                if bk["status"] == "Booked":
                    st_badge, progress_val, stage_txt = "badge-mod", 40, "Confirmed — Awaiting Departure"
                elif bk["status"] == "Completed":
                    st_badge, progress_val, stage_txt = "badge-low", 100, "Journey Completed — Review Unlocked"
                else:
                    st_badge, progress_val, stage_txt = "badge-high", 100, "Cancelled — 100% Refund Credited to Wallet"

                with st.container(border=True):
                    top1, top2, top3, top4 = st.columns([2.3, 1.1, 1.1, 1.2])
                    top1.markdown(
                        f"#### ✈️ `{bk['pnr']}` — {bk['airline']}  \n"
                        f"**{orig_city} (`{bk['origin']}`)** → **{dest_city} (`{bk['destination']}`)**  \n"
                        f"<span class='badge {st_badge}'>{bk['status']}</span> "
                        f"<span style='color:#475569;font-size:13px'>{stage_txt}</span>",
                        unsafe_allow_html=True,
                    )
                    top2.metric("Total Paid", f"₹{bk['fare_paid']:,.0f}")
                    top3.metric("Predicted Delay", format_duration(bk["predicted_delay_min"]))
                    top4.metric("Class / Pax", f"{bk['travel_class']} · {bk['passengers']}")

                    st.progress(progress_val, text=f"Booking Timeline: {stage_txt}")

                    # Complete E-Ticket details grid
                    with st.expander(f"📋 Full E-Ticket & Status Details ({bk['pnr']})", expanded=(bk["status"] == "Booked")):
                        e1, e2, e3 = st.columns(3)
                        e1.markdown(
                            f"**Passenger:** {fresh_user['full_name']}  \n"
                            f"**Account:** `@{fresh_user['username']}`  \n"
                            f"**Email:** `{fresh_user['email']}`  \n"
                            f"**Booked On:** `{bk['created_at'].replace('T', ' ')}`"
                        )
                        e2.markdown(
                            f"**From:** {orig_name} (`{bk['origin']}`)  \n"
                            f"**To:** {dest_name} (`{bk['destination']}`)  \n"
                            f"**Departure:** `{bk['departure_dt'].replace('T', ' ')}`  \n"
                            f"**Sched. Arrival:** `{bk['scheduled_arrival_dt'].replace('T', ' ')}`"
                        )
                        act_delay_show = (
                            f"{format_duration(bk['actual_delay_min'])}"
                            if bk["actual_delay_min"] is not None
                            else "Pending arrival"
                        )
                        e3.markdown(
                            f"**Pred. Arrival:** `{bk['predicted_arrival_dt'].replace('T', ' ')}`  \n"
                            f"**Actual Delay:** {act_delay_show}  \n"
                            f"**Weather:** {bk['weather_summary'] or '—'}  \n"
                            f"**Care / Remedy:** `{bk['care_provided']}`"
                        )

                        # Receipt summary & downloadable e-ticket
                        pay_note = (
                            f"REFUNDED ₹{bk['fare_paid']:,.0f} back to Travel Wallet"
                            if "Cancelled" in bk["status"]
                            else f"PAID ₹{bk['fare_paid']:,.0f} (₹{per_pax:,.0f} × {bk['passengers']} pax) from Travel Wallet"
                        )
                        st.caption(f"💳 **Payment Status:** {pay_note}")

                        ticket_txt = (
                            f"=== FLIGHTSENSE E-TICKET ===\n"
                            f"PNR: {bk['pnr']}\n"
                            f"Status: {bk['status']}\n"
                            f"Passenger: {fresh_user['full_name']} ({fresh_user['email']})\n"
                            f"Airline: {bk['airline']} | Class: {bk['travel_class']} | Passengers: {bk['passengers']}\n"
                            f"From: {orig_name} ({bk['origin']})\n"
                            f"To: {dest_name} ({bk['destination']})\n"
                            f"Departure: {bk['departure_dt'].replace('T', ' ')}\n"
                            f"Scheduled Arrival: {bk['scheduled_arrival_dt'].replace('T', ' ')}\n"
                            f"Predicted Arrival: {bk['predicted_arrival_dt'].replace('T', ' ')} (Est. Delay: {bk['predicted_delay_min']} min)\n"
                            f"Actual/Simulated Delay: {act_delay_show}\n"
                            f"Weather: {bk['weather_summary'] or 'N/A'}\n"
                            f"Care / Compensation: {bk['care_provided']}\n"
                            f"Payment: {pay_note}\n"
                            f"Booked At: {bk['created_at'].replace('T', ' ')}\n"
                            f"============================\n"
                        )
                        st.download_button(
                            "⬇️ Download E-Ticket / Receipt (.txt)",
                            data=ticket_txt,
                            file_name=f"FlightSense_{bk['pnr']}.txt",
                            mime="text/plain",
                            key=f"dl_{bk['id']}",
                        )

                    if bk["status"] == "Booked":
                        sim_c1, sim_c2, sim_c3 = st.columns([2.0, 1.0, 1.0])
                        outcome = sim_c1.selectbox(
                            "Simulate journey outcome",
                            [
                                "Predicted Delay",
                                "On Time (0 min delay)",
                                "Severe Delay (+4 hr)",
                                "Overnight Delay (+7.5 hr)",
                                "Cancelled (100% Refund)",
                            ],
                            key=f"sim_opt_{bk['id']}",
                        )
                        if sim_c2.button("▶ Simulate Journey", key=f"sim_btn_{bk['id']}", type="primary", use_container_width=True):
                            ok, msg = simulate_booking(bk["id"], fresh_user["id"], outcome)
                            if ok:
                                st.success(msg)
                                st.rerun()
                            else:
                                st.error(msg)
                        if sim_c3.button("✖ Cancel & Refund", key=f"cancel_btn_{bk['id']}", use_container_width=True):
                            ok, msg = simulate_booking(bk["id"], fresh_user["id"], "Cancelled (100% Refund)")
                            if ok:
                                st.success(msg)
                                st.rerun()
                            else:
                                st.error(msg)
                    else:
                        act_delay = int(bk["actual_delay_min"] if bk["actual_delay_min"] is not None else bk["predicted_delay_min"])
                        st.caption(f"**Actual/Simulated Delay:** {format_duration(act_delay)} • **Care / Remedy:** `{bk['care_provided']}`")
                        if bk["experience_shared"]:
                            st.success("✓ Experience already shared and published to Passenger Reviews!")
                        else:
                            with st.expander(f"✍️ Share Your Verified Experience for {bk['pnr']}"):
                                with st.form(f"vrev_form_{bk['id']}"):
                                    vr_rate = st.slider("Overall Rating", 1, 5, 4, key=f"vrate_{bk['id']}")
                                    vr_comp = st.selectbox(
                                        "Compensation / Care Received",
                                        [
                                            bk["care_provided"] or "None Required",
                                            "None Required",
                                            "Updates & Priority Assistance",
                                            "Complimentary Meals / Refreshments",
                                            "Meals + Alternate Flight / Full Refund",
                                            "Hotel Room + Transfer + Meals",
                                            "Full Refund",
                                        ],
                                        key=f"vcomp_{bk['id']}",
                                    )
                                    vr_comment = st.text_area("Share your journey experience & tips for future travellers", key=f"vcom_{bk['id']}")
                                    if st.form_submit_button("Publish Verified Review", type="primary"):
                                        ok, msg, csv_entry = record_verified_review(bk["id"], fresh_user["id"], vr_rate, vr_comp, vr_comment)
                                        if ok and csv_entry:
                                            save_review(csv_entry)
                                            st.success(msg)
                                            st.rerun()
                                        else:
                                            st.error(msg)

# ---------------------------------------------------------------------------
# TAB 4: Compensation & Passenger Rights
# ---------------------------------------------------------------------------
with tabs[3]:
    st.subheader("Passenger Rights & Delay Compensation Estimator")
    st.caption("Covers food/refreshments, hotel room & transfers, rebooking/refunds, denied boarding, missed connections, and baggage issues (India DGCA + EU261 reference).")

    sit_map = {
        "Flight Delayed": "delay",
        "Flight Cancelled": "cancelled",
        "Denied Boarding (Overbooking)": "denied_boarding",
        "Missed Connection": "missed_connection",
        "Baggage Lost / Delayed": "baggage",
    }
    sit_label = st.radio("Select disruption situation", list(sit_map.keys()), horizontal=True)
    situation = sit_map[sit_label]

    r1, r2, r3, r4 = st.columns(4)
    with r1:
        delay_hrs = st.number_input("Delay / Wait Duration (hours)", 0.0, 48.0, 4.0, 0.5)
    with r2:
        block_cat = st.selectbox(
            "Scheduled Block Time",
            ["short", "medium", "long"],
            index=1,
            format_func=lambda x: {"short": "≤ 2.5 hours", "medium": "2.5 – 5 hours", "long": "> 5 hours"}[x],
        )
    with r3:
        dep_hr = st.number_input("Scheduled Departure Hour (0–23)", 0, 23, 21)
    with r4:
        fare_val = st.number_input("Ticket One-Way Fare (₹)", 500, 150000, 6500, 500)

    r5, r6, r7, r8 = st.columns(4)
    with r5:
        flight_scope = st.radio("Flight Type", ["Domestic (India)", "International"], horizontal=True)
    with r6:
        notice_hrs = st.number_input("Advance Notice Given (hours)", 0, 720, 2, help="Relevant mainly for cancellations.")
    with r7:
        dist_for_eu = st.number_input("Approx. Route Distance (km)", 100, 15000, 1740, 100)
    with r8:
        extraordinary = st.checkbox("Extraordinary event? (severe weather / ATC / security)")

    res = policy_assistant(
        delay_hours=delay_hrs,
        block_time=block_cat,
        departure_hour=int(dep_hr),
        domestic=(flight_scope == "Domestic (India)"),
        situation=situation,
        fare_inr=fare_val,
        notice_hours=notice_hrs,
        extraordinary=extraordinary,
        distance_km=int(dist_for_eu),
    )

    k1, k2, k3 = st.columns(3)
    k1.metric("🍽️ Food & Refreshments", "Likely Eligible" if res["meal_eligible"] else "Not Reached")
    k2.metric("🏨 Hotel Room & Transfer", "Likely Eligible" if res["hotel_eligible"] else "Not Reached")
    k3.metric("💳 Refund / Rebooking", "Likely Eligible" if res["refund_eligible"] else "Monitor Status")

    for ent in res["entitlements"]:
        cls = "ok" if "Likely" in ent["status"] or "Action" in ent["status"] else ("warn" if "Caution" in ent["status"] or "Check" in ent["status"] else "info")
        st.markdown(
            f"<div class='status-card {cls}'><b>{ent['category']} — {ent['status']}</b><br>{ent['detail']}</div>",
            unsafe_allow_html=True,
        )

    st.info(f"**💰 Cash Compensation Guidance:** {res['cash_compensation']}")

    c_doc, c_esc = st.columns(2)
    with c_doc:
        st.markdown("#### Documents Checklist")
        for i, doc in enumerate(res["documents"]):
            st.checkbox(doc, key=f"doc_chk_{situation}_{i}")
    with c_esc:
        st.markdown("#### Escalation Steps")
        for step in res["escalation"]:
            st.markdown(f"- {step}")
        l1, l2, l3 = st.columns(3)
        l1.link_button("DGCA India", "https://www.dgca.gov.in/", use_container_width=True)
        l2.link_button("AirSewa Portal", "https://www.airsewa.gov.in/", use_container_width=True)
        l3.link_button("MoCA", "https://www.civilaviation.gov.in/", use_container_width=True)

    st.caption(res["disclaimer"])

# ---------------------------------------------------------------------------
# TAB 5: Travel Planner
# ---------------------------------------------------------------------------
with tabs[4]:
    st.subheader("Complete Onward Travel Planner")
    p_col1, p_col2 = st.columns(2)
    with p_col1:
        arr_code = airport_select("Arrival Airport", "DEL", "planner_arrival")
    with p_col2:
        final_dest = st.text_input("Final Destination / Hotel / Landmark", "Taj Mahal, Agra", key="planner_dest")

    airports_df = get_airports()
    match_row = airports_df[airports_df["code"] == arr_code]
    if not match_row.empty:
        ap = match_row.iloc[0]
        origin_addr = f"{ap['airport_name']}, {ap['city']}, {ap['state']}, India"
    else:
        origin_addr = f"{arr_code} Airport, India"
    dest_addr = f"{final_dest}, India"

    travel_mode = st.radio(
        "Preferred Transport Mode",
        ["🚕 Cab / Car", "🚌 Bus", "🚆 Train", "🚲 Bike", "🚶 Walk", "✈️ Connecting Flight"],
        horizontal=True,
    )

    # Auto-load Cab / Bike / Walk estimates by default (free OpenStreetMap, cached!)
    st.markdown("### 🚗 Onward Travel Options (Auto-loaded by Default)")
    default_osm = fetch_default_osm_routes(origin_addr, dest_addr)
    if default_osm["status"] == "OK" and default_osm["modes"]:
        d_cols = st.columns(3)
        for col, m in zip(d_cols, default_osm["modes"]):
            with col:
                with st.container(border=True):
                    st.markdown(f"**{m['label']}**")
                    st.metric("Distance", m["distance"])
                    st.metric("Est. Time", m["duration"])
                    st.caption(m["note"])
                    st.link_button("Open Route", google_maps_route_url(origin_addr, dest_addr, m["mode"]), use_container_width=True)
    else:
        st.caption("Showing direct map links below (automatic geocoding timed out for this landmark).")

    # Always show Bus, Train & Connecting Flight options right below
    tr1, tr2, tr3 = st.columns(3)
    with tr1:
        with st.container(border=True):
            st.markdown("**🚌 Bus / Public Transit**")
            st.caption("Check live bus routes, metro & timetable (add Google Maps key in sidebar for exact live fares & timings).")
            st.link_button("Bus Directions", google_maps_route_url(origin_addr, dest_addr, "transit"), use_container_width=True)
    with tr2:
        with st.container(border=True):
            st.markdown("**🚆 Train / Metro Rail**")
            st.caption("Best for intercity travel & airport metro transfers.")
            st.link_button("Train Directions", google_maps_route_url(origin_addr, dest_addr, "transit"), use_container_width=True)
    with tr3:
        with st.container(border=True):
            st.markdown("**✈️ Connecting Flight**")
            st.caption("Recommended for long-distance intercity hops.")
            fl_url_def = "https://www.google.com/travel/flights?q=" + requests.utils.quote(f"flights from {arr_code} to {final_dest}")
            st.link_button("Search Flights", fl_url_def, use_container_width=True)

    if st.button("🗺️ Refresh Full Step-by-Step Route & Nearby Attractions", type="primary"):
        g_travel = GoogleTravelService(google_key)
        osm = OpenRouteService()

        if g_travel.configured():
            st.markdown("### Route Comparison (Google Maps API)")
            results = []
            for label, gmode, note in [
                ("🚕 Cab / Car", "driving", "Door-to-door; traffic aware"),
                ("🚌 Bus", "transit", "Public transit timetable"),
                ("🚆 Train", "transit", "Intercity / metro rail"),
                ("🚲 Bike", "bicycling", "Short local trips"),
                ("🚶 Walk", "walking", "Nearby stops only"),
            ]:
                r = g_travel.directions(origin_addr, dest_addr, gmode)
                if r["status"] == "OK" and r["routes"]:
                    rt = r["routes"][0]
                    results.append({
                        "label": label,
                        "dist": rt["distance"],
                        "dur": rt["duration_in_traffic"] or rt["duration"],
                        "sec": rt["duration_seconds"],
                        "note": note,
                        "mode": gmode,
                        "steps": rt["steps"],
                    })
            if results:
                fastest = min(results, key=lambda x: x["sec"] or 10**12)
                cols = st.columns(min(3, len(results)))
                for c, item in zip(cols, results[:3]):
                    badge = " ⭐ FASTEST" if item == fastest else ""
                    with c:
                        st.markdown(f"**{item['label']}**{badge}")
                        st.metric("Distance", item["dist"])
                        st.metric("Est. Time", item["dur"])
                        st.caption(item["note"])
                        st.link_button("Open Route", google_maps_route_url(origin_addr, dest_addr, item["mode"]))
            else:
                st.warning("Google Maps API key could not return routes yet (check that Billing & Directions API are enabled in Google Cloud Console). Using free OpenStreetMap fallback below.")

            geo_dest = g_travel.geocode(dest_addr)
            hotels = g_travel.search_places(f"hotels near {dest_addr}", geo_dest if geo_dest["status"] == "OK" else None)
            sights = g_travel.search_places(f"tourist attractions near {dest_addr}", geo_dest if geo_dest["status"] == "OK" else None)
            if hotels.get("status") != "OK" and default_osm.get("dest_loc"):
                en_fb = default_osm["dest_loc"]
                hotels = osm.nearby_places(en_fb["latitude"], en_fb["longitude"], category="hotel", radius_m=8000, limit=5)
                sights = osm.nearby_places(en_fb["latitude"], en_fb["longitude"], category="attraction", radius_m=8000, limit=5)
        else:
            st.info("Using free **OpenStreetMap (Nominatim + OSRM + Overpass)** for routing & nearby places. Add a Google Maps API key in the sidebar for live traffic and transit timetables.")
            st_loc = osm.geocode(origin_addr)
            en_loc = osm.geocode(dest_addr)

            if st_loc["status"] == "OK" and en_loc["status"] == "OK":
                cards = []
                for label, rmode, note in [
                    ("🚕 Cab / Car", "driving", "Fastest door-to-door road option"),
                    ("🚲 Bike", "bicycling", "Practical for short local distances"),
                    ("🚶 Walk", "walking", "Suitable only for nearby stops"),
                ]:
                    rr = osm.route(st_loc, en_loc, rmode)
                    if rr["status"] == "OK":
                        rt = rr["routes"][0]
                        cards.append((label, rt["distance_text"], rt["duration_text"], note, rmode, rt["steps"]))

                if cards:
                    cols = st.columns(len(cards))
                    for col, (label, dt_txt, tm_txt, note, rmode, _) in zip(cols, cards):
                        with col:
                            st.markdown(f"**{label}**")
                            st.metric("Distance", dt_txt)
                            st.metric("Est. Time", tm_txt)
                            st.caption(note)
                            st.link_button("Google Maps", google_maps_route_url(origin_addr, dest_addr, rmode))

                    if cards[0][5]:
                        with st.expander("Step-by-step road directions"):
                            for i, stp in enumerate(cards[0][5][:15], 1):
                                st.markdown(f"{i}. {stp['instruction']} — `{stp['distance']} · {stp['duration']}`")

                hotels = osm.nearby_places(en_loc["latitude"], en_loc["longitude"], category="hotel", radius_m=6000, limit=5)
                sights = osm.nearby_places(en_loc["latitude"], en_loc["longitude"], category="attraction", radius_m=8000, limit=5)
            else:
                st.warning("Could not automatically geocode one of the addresses. Use the embedded map and direct link below.")
                hotels = {"status": "ERROR", "places": []}
                sights = {"status": "ERROR", "places": []}

        st.markdown("### Nearby Hotels & Attractions")
        np1, np2 = st.columns(2)
        with np1:
            st.markdown("**🏨 Hotels near destination**")
            if hotels["status"] == "OK" and hotels["places"]:
                for p in hotels["places"][:5]:
                    rating = f" • ⭐ {p['rating']}" if p.get("rating") else ""
                    link = f" ([Map]({p['url']}))" if p.get("url") else ""
                    st.markdown(f"- **{p['name']}**{rating}{link}  \n  <small>{p['address']}</small>", unsafe_allow_html=True)
            else:
                st.caption("No hotel data returned for this query.")
        with np2:
            st.markdown("**📸 Tourist Attractions**")
            if sights["status"] == "OK" and sights["places"]:
                for p in sights["places"][:5]:
                    rating = f" • ⭐ {p['rating']}" if p.get("rating") else ""
                    link = f" ([Map]({p['url']}))" if p.get("url") else ""
                    st.markdown(f"- **{p['name']}**{rating}{link}  \n  <small>{p['address']}</small>", unsafe_allow_html=True)
            else:
                st.caption("No attraction data returned for this query.")

        if travel_mode == "✈️ Connecting Flight":
            fl_url = "https://www.google.com/travel/flights?q=" + requests.utils.quote(f"flights from {arr_code} to {final_dest}")
            st.link_button("Search Connecting Flights on Google Flights", fl_url)

        g_embed_mode = "driving" if "Cab" in travel_mode or "Flight" in travel_mode else ("transit" if "Bus" in travel_mode or "Train" in travel_mode else ("bicycling" if "Bike" in travel_mode else "walking"))
        components.iframe(google_maps_embed_url(origin_addr, dest_addr, g_embed_mode), height=420)
        st.link_button("Open full directions in Google Maps", google_maps_route_url(origin_addr, dest_addr, g_embed_mode))

    # -----------------------------------------------------------------------
    # Preference-Based City Food & Hotel Recommender
    # -----------------------------------------------------------------------
    st.divider()
    st.markdown("### 🍛 Personalised Food & 🏨 Hotel Recommender (Based on City & Your Preferences)")
    st.caption("Select your destination city, food taste (spice level & style), hotel budget range, and needed facilities — FlightSense matches the best options for you!")

    default_city = str(match_row.iloc[0]["city"]) if not match_row.empty else "Chennai"

    pref_c1, pref_c2 = st.columns(2)
    with pref_c1:
        rec_city = st.text_input("Destination City", value=default_city, key="pref_city")
        spice_pref = st.select_slider(
            "Spice Level Preference",
            options=["Mild", "Medium", "Spicy 🔥", "Extra Spicy 🌶️"],
            value="Spicy 🔥",
            key="pref_spice",
        )
        cuisine_pref = st.multiselect(
            "Food Type / Cuisine",
            ["South Indian", "North Indian", "Street Food", "Biryani / Mughlai", "Vegetarian", "Non-Veg", "Coastal / Seafood", "Cafe / Desserts"],
            default=["South Indian", "Biryani / Mughlai"],
            key="pref_cuisine",
        )
    with pref_c2:
        hotel_range = st.slider(
            "Hotel Budget Range per Night (₹)",
            min_value=800,
            max_value=25000,
            value=(2000, 6500),
            step=500,
            key="pref_hotel_budget",
        )
        facilities_pref = st.multiselect(
            "Preferred Hotel Facilities",
            ["Free Wi-Fi", "Breakfast Included", "AC", "Airport Shuttle", "Parking", "Swimming Pool", "Gym", "Room Service", "Family Friendly"],
            default=["Free Wi-Fi", "Breakfast Included", "AC"],
            key="pref_facilities",
        )

    CITY_FOOD_CATALOG = {
        "chennai": [
            {"dish": "Chettinad Chicken / Pepper Fry", "tags": ["South Indian", "Non-Veg", "Spicy 🔥", "Extra Spicy 🌶️"], "area": "T. Nagar / Anna Nagar", "price": "₹350–₹700"},
            {"dish": "Dindigul / Ambur Mutton Biryani", "tags": ["Biryani / Mughlai", "South Indian", "Non-Veg", "Spicy 🔥"], "area": "Triplicane / Adyar", "price": "₹280–₹550"},
            {"dish": "Ghee Roast Dosa & Filter Coffee", "tags": ["South Indian", "Vegetarian", "Mild", "Medium"], "area": "Mylapore / Besant Nagar", "price": "₹120–₹300"},
            {"dish": "Kothu Parotta & Sundal", "tags": ["Street Food", "South Indian", "Spicy 🔥", "Non-Veg", "Vegetarian"], "area": "Marina Beach / Velachery", "price": "₹150–₹350"},
        ],
        "delhi": [
            {"dish": "Chole Bhature & Lassi", "tags": ["North Indian", "Street Food", "Vegetarian", "Medium", "Spicy 🔥"], "area": "Paharganj / Chandni Chowk", "price": "₹120–₹300"},
            {"dish": "Butter Chicken / Nihari", "tags": ["North Indian", "Biryani / Mughlai", "Non-Veg", "Medium", "Spicy 🔥"], "area": "Karol Bagh / Jama Masjid", "price": "₹350–₹800"},
            {"dish": "Spicy Aloo Tikki & Gol Gappe", "tags": ["Street Food", "Vegetarian", "Spicy 🔥", "Extra Spicy 🌶️"], "area": "Connaught Place / Lajpat Nagar", "price": "₹80–₹200"},
            {"dish": "Old Delhi Chicken Biryani", "tags": ["Biryani / Mughlai", "Non-Veg", "Spicy 🔥"], "area": "Nizamuddin / Old Delhi", "price": "₹250–₹500"},
        ],
        "mumbai": [
            {"dish": "Vada Pav with Dry Garlic Chutney", "tags": ["Street Food", "Vegetarian", "Spicy 🔥", "Extra Spicy 🌶️"], "area": "Dadar / Andheri", "price": "₹40–₹100"},
            {"dish": "Malvani Fish Curry & Bombil Fry", "tags": ["Coastal / Seafood", "Non-Veg", "Spicy 🔥"], "area": "Bandra / Dadar", "price": "₹400–₹900"},
            {"dish": "Pav Bhaji (Butter / Extra Spicy)", "tags": ["Street Food", "Vegetarian", "Medium", "Spicy 🔥"], "area": "Juhu / Girgaon Chowpatty", "price": "₹150–₹320"},
            {"dish": "Irani Chai & Bun Maska", "tags": ["Cafe / Desserts", "Vegetarian", "Mild"], "area": "Colaba / Fort", "price": "₹120–₹280"},
        ],
        "hyderabad": [
            {"dish": "Hyderabadi Dum Biryani & Mirchi ka Salan", "tags": ["Biryani / Mughlai", "Non-Veg", "Spicy 🔥", "Extra Spicy 🌶️"], "area": "Banjara Hills / Charminar", "price": "₹280–₹600"},
            {"dish": "Andhra Gongura Chicken / Meals", "tags": ["South Indian", "Non-Veg", "Vegetarian", "Extra Spicy 🌶️", "Spicy 🔥"], "area": "Gachibowli / Jubilee Hills", "price": "₹300–₹650"},
            {"dish": "Osmania Biscuits & Irani Chai", "tags": ["Cafe / Desserts", "Vegetarian", "Mild"], "area": "Old City / Begumpet", "price": "₹80–₹200"},
        ],
        "bengaluru": [
            {"dish": "Benne Masala Dosa & Filter Coffee", "tags": ["South Indian", "Vegetarian", "Mild", "Medium"], "area": "Jayanagar / Malleshwaram", "price": "₹120–₹260"},
            {"dish": "Donne Biryani (Spicy Green Masala)", "tags": ["Biryani / Mughlai", "South Indian", "Non-Veg", "Spicy 🔥"], "area": "Koramangala / Indiranagar", "price": "₹250–₹500"},
            {"dish": "Bisi Bele Bath & Khara Bath", "tags": ["South Indian", "Vegetarian", "Medium", "Spicy 🔥"], "area": "Basavanagudi / MG Road", "price": "₹100–₹240"},
        ],
        "kolkata": [
            {"dish": "Kathi Roll & Spicy Phuchka", "tags": ["Street Food", "Non-Veg", "Vegetarian", "Spicy 🔥", "Extra Spicy 🌶️"], "area": "Park Street / New Market", "price": "₹100–₹250"},
            {"dish": "Kosha Mangsho & Luchi", "tags": ["Non-Veg", "North Indian", "Spicy 🔥"], "area": "Gariahat / Ballygunge", "price": "₹350–₹700"},
            {"dish": "Mishti Doi & Rosogolla", "tags": ["Cafe / Desserts", "Vegetarian", "Mild"], "area": "Shyambazar / Park Street", "price": "₹80–₹200"},
        ],
        "goa": [
            {"dish": "Goan Vindaloo & Recheado Fish", "tags": ["Coastal / Seafood", "Non-Veg", "Spicy 🔥", "Extra Spicy 🌶️"], "area": "Panaji / Calangute", "price": "₹400–₹850"},
            {"dish": "Goan Fish Curry Rice Thali", "tags": ["Coastal / Seafood", "Non-Veg", "Medium"], "area": "Baga / Margao", "price": "₹280–₹550"},
            {"dish": "Bebinca & Beach Cafe Bowls", "tags": ["Cafe / Desserts", "Vegetarian", "Mild"], "area": "Anjuna / Panaji", "price": "₹250–₹600"},
        ],
        "jaipur": [
            {"dish": "Laal Maas (Fiery Rajasthani Mutton)", "tags": ["North Indian", "Non-Veg", "Extra Spicy 🌶️", "Spicy 🔥"], "area": "C-Scheme / MI Road", "price": "₹450–₹900"},
            {"dish": "Dal Baati Churma", "tags": ["North Indian", "Vegetarian", "Mild", "Medium"], "area": "Old City / Bani Park", "price": "₹280–₹550"},
            {"dish": "Pyaaz Kachori & Mirchi Bada", "tags": ["Street Food", "Vegetarian", "Spicy 🔥"], "area": "Johari Bazar", "price": "₹60–₹150"},
        ],
        "kochi": [
            {"dish": "Karimeen Pollichathu & Fish Moilee", "tags": ["Coastal / Seafood", "South Indian", "Non-Veg", "Spicy 🔥", "Medium"], "area": "Fort Kochi / Marine Drive", "price": "₹350–₹750"},
            {"dish": "Appam, Egg Curry & Kerala Beef Fry", "tags": ["South Indian", "Non-Veg", "Spicy 🔥"], "area": "Edappally / Ernakulam", "price": "₹220–₹480"},
        ],
        "madurai": [
            {"dish": "Madurai Kari Dosa & Mutton Chukka", "tags": ["South Indian", "Non-Veg", "Spicy 🔥", "Extra Spicy 🌶️"], "area": "Anna Nagar / Simmakkal", "price": "₹200–₹450"},
            {"dish": "Jigarthanda & Parotta Salna", "tags": ["Street Food", "Cafe / Desserts", "South Indian", "Spicy 🔥", "Mild"], "area": "Meenakshi Amman Area", "price": "₹100–₹250"},
        ],
        "coimbatore": [
            {"dish": "Kongu Chicken Pallipalayam", "tags": ["South Indian", "Non-Veg", "Spicy 🔥", "Extra Spicy 🌶️"], "area": "RS Puram / Race Course", "price": "₹280–₹550"},
            {"dish": "Arisi Paruppu Sadham & Filter Coffee", "tags": ["South Indian", "Vegetarian", "Mild", "Medium"], "area": "Gandhipuram", "price": "₹120–₹280"},
        ],
    }

    # Auto-render matched city Food & Hotel recommendations immediately (no click needed!)
    city_key = rec_city.strip().lower()
    city_clean = rec_city.strip().title() or "Chennai"
    low_b, high_b = hotel_range
    tier_label = "Budget Stay" if high_b <= 3000 else ("Mid-Range Comfort" if high_b <= 8000 else "Premium / Luxury")

    food_pool = CITY_FOOD_CATALOG.get(city_key, [
        {"dish": f"{city_clean} Local Spicy Thali / Curry", "tags": ["South Indian", "North Indian", "Spicy 🔥", "Extra Spicy 🌶️", "Non-Veg", "Vegetarian"], "area": "City Centre", "price": "₹250–₹550"},
        {"dish": f"{city_clean} Famous Street Food & Chaat", "tags": ["Street Food", "Vegetarian", "Medium", "Spicy 🔥"], "area": "Main Market Area", "price": "₹80–₹220"},
        {"dish": f"{city_clean} Special Biryani / Rice Bowl", "tags": ["Biryani / Mughlai", "Non-Veg", "Medium", "Spicy 🔥"], "area": "Station / Airport Road", "price": "₹250–₹500"},
        {"dish": f"{city_clean} Classic Cafe & Desserts", "tags": ["Cafe / Desserts", "Vegetarian", "Mild"], "area": "City Plaza", "price": "₹180–₹400"},
    ])

    wanted_tags = set(cuisine_pref) | {spice_pref}
    scored_food = []
    for item in food_pool:
        hits = [t for t in item["tags"] if t in wanted_tags]
        score = len(hits) + (2 if spice_pref in item["tags"] else 0)
        scored_food.append((score, hits, item))
    scored_food.sort(key=lambda x: x[0], reverse=True)

    live_hotels = fetch_osm_hotels(city_clean)

    rf_col1, rf_col2 = st.columns(2)
    with rf_col1:
        st.markdown(f"#### 🍛 Best Food Picks in **{city_clean}**")
        st.caption(f"Matched for: **{spice_pref}** • {', '.join(cuisine_pref) if cuisine_pref else 'Any cuisine'}")
        for score, hits, item in scored_food[:4]:
            with st.container(border=True):
                st.markdown(f"**{item['dish']}**  \nArea: `{item['area']}` • Typical: **{item['price']}**")
                st.caption(f"Match: {', '.join(hits) if hits else 'Popular local pick'}")
        q_food = requests.utils.quote(f"{spice_pref.replace('🔥','').replace('🌶️','').strip()} {' '.join(cuisine_pref)} restaurants in {city_clean}")
        st.link_button(f"🔍 Search Live Restaurants in {city_clean}", f"https://www.google.com/maps/search/?api=1&query={q_food}", use_container_width=True)

    with rf_col2:
        st.markdown(f"#### 🏨 Hotel Picks in **{city_clean}** ({tier_label})")
        st.caption(f"Budget: **₹{low_b:,} – ₹{high_b:,} / night** • Facilities: {', '.join(facilities_pref) if facilities_pref else 'Standard'}")
        if live_hotels:
            for hp in live_hotels[:4]:
                with st.container(border=True):
                    st.markdown(f"**{hp['name']}**  \n`{tier_label}` • Target: **₹{low_b:,}–₹{high_b:,}/night**")
                    st.caption(f"{hp['address']} • Look for: {', '.join(facilities_pref[:4]) if facilities_pref else 'Standard amenities'}")
                    if hp.get("url"):
                        st.markdown(f"[View on Map]({hp['url']})")
        else:
            with st.container(border=True):
                st.markdown(f"**Recommended Stay Zone: Near {city_clean} Airport / City Centre**")
                st.caption(f"Target **{tier_label}** hotels in **₹{low_b:,}–₹{high_b:,}/night** with: **{', '.join(facilities_pref) if facilities_pref else 'AC & Wi-Fi'}**.")
        q_hotel = requests.utils.quote(f"{tier_label} hotels in {city_clean} under {high_b} INR {' '.join(facilities_pref[:3])}")
        st.link_button(f"🔍 Search Matching Hotels in {city_clean}", f"https://www.google.com/maps/search/?api=1&query={q_hotel}", use_container_width=True)

# ---------------------------------------------------------------------------
# TAB 6: Passenger Reviews (Community)
# ---------------------------------------------------------------------------
with tabs[5]:
    st.subheader("Passenger Stories & Real Delay Feedback")
    reviews_df = load_reviews()

    rev_left, rev_right = st.columns([1.15, 1])
    with rev_left:
        filter_airline = st.selectbox("Filter by airline", ["All"] + sorted(data["airline"].unique().tolist()))
        shown = reviews_df if filter_airline == "All" else reviews_df[reviews_df["airline"] == filter_airline]
        if shown.empty:
            st.info("No reviews yet for this filter. Be the first to share your experience!")
        else:
            for _, rv in shown.iterrows():
                with st.container(border=True):
                    stars = "⭐" * int(min(5, max(1, rv.get("rating", 4))))
                    st.markdown(f"**{rv['name']}** • `{rv['airline']}` ({rv['route']}) — {stars}")
                    st.write(rv["comment"])
                    st.caption(f"Date: {rv['date']} • Delay: {int(rv['delay_minutes'])} min • Care received: {rv['compensation_received']}")

    with rev_right:
        st.markdown("#### Share Your Flight Experience")
        with st.form("review_form", clear_on_submit=True):
            r_name = st.text_input("Your Name", placeholder="e.g. Suresh K.")
            r_air = st.selectbox("Airline", sorted(data["airline"].unique().tolist()))
            r_route = st.text_input("Route (e.g. MAA-DEL)", value="MAA-DEL")
            r_rate = st.slider("Overall Rating", 1, 5, 4)
            r_delay = st.number_input("Delay Experienced (min)", 0, 2000, 0, 15)
            r_comp = st.selectbox(
                "Compensation / Care Received",
                [
                    "None Required",
                    "Updates & Priority Assistance",
                    "Complimentary Meals / Refreshments",
                    "Meals + Alternate Flight / Full Refund",
                    "Hotel Room + Transfer + Meals",
                    "Full Refund",
                ],
            )
            r_comment = st.text_area("Your review / tip for future travellers")
            submitted = st.form_submit_button("Submit Review", type="primary")
            if submitted:
                if not r_name.strip() or not r_comment.strip():
                    st.warning("Please enter both your name and review comment.")
                else:
                    save_review({
                        "date": str(dt.date.today()),
                        "name": r_name.strip(),
                        "airline": r_air,
                        "route": r_route.strip().upper(),
                        "rating": r_rate,
                        "delay_minutes": int(r_delay),
                        "compensation_received": r_comp,
                        "comment": r_comment.strip(),
                    })
                    st.success("Thank you! Your review has been saved to passenger_reviews.csv.")
                    st.rerun()

# ---------------------------------------------------------------------------
# TAB 7: Model Performance
# ---------------------------------------------------------------------------
with tabs[6]:
    st.subheader("ML Pipeline & Model Evaluation")
    if bundle is None:
        st.warning("Train models first using the sidebar button.")
    else:
        sm = bundle["summary"]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Best Classifier", sm.get("best_classifier", "—"))
        m2.metric("Best Regressor", sm.get("best_regressor", "—"))
        m3.metric("K-Means Silhouette", f"{sm.get('silhouette_score', 0):.3f}")
        m4.metric("Training Records", f"{sm.get('records', 0):,}")
        st.caption(f"Last trained: {sm.get('trained_at', 'Unknown')} • Active non-cancelled records: {sm.get('active_records', 0):,}")

        mc1, mc2 = st.columns(2)
        with mc1:
            st.markdown("#### Classification Comparison (Delay ≥ 30 min)")
            cls_df = pd.DataFrame(sm.get("classifier_comparison", []))
            if not cls_df.empty:
                st.dataframe(cls_df, use_container_width=True, hide_index=True)
                fig_cls = px.bar(
                    cls_df.melt(id_vars="model", value_vars=["accuracy", "precision", "recall", "f1_score", "roc_auc"]),
                    x="variable", y="value", color="model", barmode="group",
                    labels={"variable": "Metric", "value": "Score"},
                )
                fig_cls.update_layout(height=300, margin=dict(t=15, b=15), yaxis_range=[0, 1])
                st.plotly_chart(fig_cls, use_container_width=True)

        with mc2:
            st.markdown("#### Regression Comparison (Delay Duration)")
            reg_df = pd.DataFrame(sm.get("regressor_comparison", []))
            if not reg_df.empty:
                st.dataframe(reg_df, use_container_width=True, hide_index=True)

        st.markdown("#### Feature Importance (%)")
        fi_df = pd.DataFrame(sm.get("feature_importance", []))
        if not fi_df.empty:
            fig_fi = px.bar(
                fi_df.sort_values("importance"),
                x="importance", y="feature", orientation="h",
                color="importance", color_continuous_scale="Viridis",
            )
            fig_fi.update_layout(height=300, coloraxis_showscale=False, margin=dict(t=10, b=10))
            st.plotly_chart(fig_fi, use_container_width=True)
