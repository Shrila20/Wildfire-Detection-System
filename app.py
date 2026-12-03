import streamlit as st
import pandas as pd
import requests
from forest import load_data, preprocess, train_model, predict_fire_risk
from geopy.geocoders import Nominatim
import folium
from streamlit_folium import st_folium

st.title("🔥 Wildfire Risk Predictor")

# ========================
# LOAD MODEL (only once)
# ========================
@st.cache_resource
def load_model():
    df = load_data()
    df = preprocess(df)
    model, _, _, _ = train_model(df)
    return model

model = load_model()

# ========================
# PREDICTION SECTION
# ========================
st.header("📊 Predict Fire Risk")

mode = st.radio("Choose Input Method", ["Place Name", "Coordinates"])
date = st.date_input("Select Date")

if mode == "Place Name":
    place = st.text_input("Enter City / Place", "Chandrapur, Maharashtra")

    if st.button("Predict Risk"):
        geolocator = Nominatim(user_agent="wildfire_app")
        location = geolocator.geocode(place)

        if location:
            lat = location.latitude
            lon = location.longitude

            result = predict_fire_risk(model, lat, lon, str(date))

            st.success(f"🔥 {place} → {result} Risk")
            st.write(f"📍 Coordinates: {lat:.2f}, {lon:.2f}")
        else:
            st.error("❌ Location not found")

else:
    lat = st.number_input("Latitude", value=22.0, key="pred_lat")
    lon = st.number_input("Longitude", value=80.0, key="pred_lon")

    if st.button("Predict Risk"):
        result = predict_fire_risk(model, lat, lon, str(date))
        st.success(f"🔥 Predicted Risk: {result}")

# ========================
# REAL-TIME FIRE DATA
# ========================
st.header("🔥 Recent Fires Near You")

lat_fire = st.number_input("Your Latitude", value=22.0, key="fire_lat")
lon_fire = st.number_input("Your Longitude", value=80.0, key="fire_lon")

if st.button("Show Recent Fires"):
    API_KEY = "e0502da55115e021b74c0ac40b64a615"  # replace this

    url = f"https://firms.modaps.eosdis.nasa.gov/api/area/csv/{API_KEY}/VIIRS_SNPP_NRT/world/1"

    try:
        df_fire = pd.read_csv(url)

        nearby = df_fire[
            (df_fire['latitude'].between(lat_fire - 2, lat_fire + 2)) &
            (df_fire['longitude'].between(lon_fire - 2, lon_fire + 2))
        ]

        if nearby.empty:
            st.warning("No recent fires nearby")
        else:
            st.success(f"🔥 Found {len(nearby)} fire(s) near you")

            st.dataframe(
                nearby[['latitude', 'longitude', 'frp', 'confidence', 'acq_date']]
            )

    except Exception:
        st.error("Error fetching data. Check API key or internet.")

# ========================
# MAP VISUALIZATION
# ========================
if st.button("Show Fires on Map"):
    API_KEY = "e0502da55115e021b74c0ac40b64a615"  # replace this

    url = f"https://firms.modaps.eosdis.nasa.gov/api/area/csv/{API_KEY}/VIIRS_SNPP_NRT/world/1"

    try:
        df_fire = pd.read_csv(url)

        nearby = df_fire[
            (df_fire['latitude'].between(lat_fire - 2, lat_fire + 2)) &
            (df_fire['longitude'].between(lon_fire - 2, lon_fire + 2))
        ]

        if nearby.empty:
            st.warning("No fires to display on map")
        else:
            st.success(f"Showing {len(nearby)} fires on map")

            # Create map centered at user location
            m = folium.Map(location=[lat_fire, lon_fire], zoom_start=6)

            # Add fire markers
            for _, row in nearby.iterrows():
                folium.CircleMarker(
                    location=[row['latitude'], row['longitude']],
                    radius=5,
                    popup=f"FRP: {row['frp']}",
                    color="red",
                    fill=True,
                    fill_opacity=0.7
                ).add_to(m)

            # Display map in Streamlit
            st_folium(m, width=700, height=500)

    except Exception as e:
        st.error("Error loading map. Check API or internet.")