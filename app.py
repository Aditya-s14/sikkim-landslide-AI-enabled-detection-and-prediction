import streamlit as st
from streamlit_extras.colored_header import colored_header
from streamlit_extras.card import card
from streamlit_extras.let_it_rain import rain
from streamlit_extras.mention import mention
from streamlit_extras.add_vertical_space import add_vertical_space
from streamlit_extras.stylable_container import stylable_container
from streamlit_extras.badges import badge
from streamlit_extras.stateful_button import button
import pandas as pd
import numpy as np
import folium
from streamlit_folium import st_folium
import plotly.express as px
from datetime import datetime, timedelta
import math
import time
import feedparser
from branca.element import Template, MacroElement

st.set_page_config(
    page_title="Sikkim Landslide AI Early Warning System",
    layout="wide",
    page_icon="🌄"
)

# --- Caching for static/simulated data ---
@st.cache_data(show_spinner=False)
def get_initial_sensors():
    return [
        {"ID": f"S{i+1}", "Lat": lat, "Lon": lon, "Status": "Active"}
        for i, (lat, lon) in enumerate([
            [27.55, 88.52], [27.60, 88.48], [27.50, 88.58], [27.65, 88.54],
            [27.58, 88.50], [27.62, 88.56], [27.48, 88.53], [27.68, 88.51]
        ])
    ]

@st.cache_data(show_spinner=False)
def get_historical_events():
    np.random.seed(42)
    n_events = 50
    base_date = datetime.now() - timedelta(days=365)
    event_dates = [base_date + timedelta(days=int(np.random.uniform(0, 365))) for _ in range(n_events)]
    event_lats = np.random.uniform(27.3, 27.8, n_events)
    event_lons = np.random.uniform(88.3, 88.7, n_events)
    event_severity = np.random.choice(["Low", "Moderate", "High"], n_events, p=[0.4, 0.4, 0.2])
    event_impact = np.random.randint(1, 100, n_events)
    return pd.DataFrame({
        "Date": event_dates,
        "Latitude": event_lats,
        "Longitude": event_lons,
        "Severity": event_severity,
        "Impact Score": event_impact
    })

# --- Sidebar navigation ---
if "nav_page" not in st.session_state:
    st.session_state.nav_page = "Live Dashboard"
st.sidebar.title("Navigation")
st.sidebar.radio(
    "Go to",
    ("Live Dashboard", "Landslide Prediction", "Detection & Warning", "Risk Identification & Mitigation", "Admin/Settings", "Chat Assistant"),
    key="nav_page"
)
page = st.session_state.nav_page

# --- Custom color theme and font size ---
st.markdown(
    """
    <style>
    .main {background-color: #f5f7fa;}
    .stSidebar {background-color: #2e4053; color: #fff;}
    .stRadio > div {color: #2e4053;}
    html, body, [class*='css']  {
        font-size: 16px !important;
        font-family: 'Segoe UI', 'Roboto', 'Arial', sans-serif !important;
    }
    h1, h2, h3, h4, h5, h6 {
        font-size: 1.2em !important;
        font-weight: 600 !important;
        margin-bottom: 0.5em !important;
    }
    .stMarkdown h2 { font-size: 1.3em !important; }
    .stMarkdown h3 { font-size: 1.1em !important; }
    /* Animated siren icon */
    @keyframes sirenPulse {
        0%, 100% { transform: scale(1); filter: drop-shadow(0 0 0 rgba(255,0,0,0)); }
        50% { transform: scale(1.15); filter: drop-shadow(0 0 12px rgba(255,0,0,0.75)); }
    }
    .siren-emoji { display:inline-block; animation: sirenPulse 1s ease-in-out infinite; }
    </style>
    """,
    unsafe_allow_html=True
)

# Show rain animation for 3 seconds only once per app session
if "rain_animation_shown" not in st.session_state:
    rain(emoji="🌧️", font_size=30, falling_speed=5, animation_length=3)
    st.session_state.rain_animation_shown = True

# --- Live Dashboard ---
if page == "Live Dashboard":
    colored_header(
        label="Live Dashboard",
        description=None,
        color_name="blue-70"
    )
    # If alerts modal is requested, show ONLY the modal content and stop rendering the rest
    params = st.query_params
    show_alerts_modal = params.get("alerts_modal", "0") == "1"
    if show_alerts_modal:
        st.markdown(
            """
            <div style='position:relative; background:#fff; border-radius:12px; padding:16px; box-shadow:0 12px 48px rgba(0,0,0,0.2); margin: 12px 0;'>
                <div style='font-size:1.4em; font-weight:800; margin-bottom:8px; color:#111;'>Active Alerts (3 locations)</div>
                <div style='color:#333; margin-bottom:12px;'>The following locations currently have active alerts in Sikkim:</div>
            </div>
            """,
            unsafe_allow_html=True
        )
        active_alert_locations = [
            {"name": "Gangtok", "lat": 27.3314, "lon": 88.6138},
            {"name": "Mangan", "lat": 27.4906, "lon": 88.5267},
            {"name": "Namchi", "lat": 27.2986, "lon": 88.6065},
        ]
        m_alerts = folium.Map(location=[27.533, 88.512], zoom_start=8, tiles="cartodbpositron")
        for loc in active_alert_locations:
            folium.Marker(
                location=[loc["lat"], loc["lon"]],
                icon=folium.Icon(color="red", icon="exclamation-sign"),
                popup=f"<b>{loc['name']}</b>"
            ).add_to(m_alerts)
        st_folium(m_alerts, width=700, height=450)
        col_close, _ = st.columns([1, 5])
        with col_close:
            if st.button("Close", key="close_alerts_modal_btn"):
                st.query_params.clear()
                st.rerun()
        st.stop()
    st.markdown('<div style="font-size:1.5em; font-weight:800; margin-bottom:0.5em;"><b>AI-driven detection and early warning for Landslides, Avalanches and Cavings</b></div>', unsafe_allow_html=True)
    st.write(":rainbow[Disaster Management System]")
    add_vertical_space(1)
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown("""
            <div style='text-align:center;'>
                <div style='font-size:1.1em; color:#fff;'>Current Risk Level</div>
                <div style='font-size:2.2em; font-weight:700; margin-top:0.2em;'>🟠 Moderate</div>
            </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown("""
            <div style='text-align:center;'>
                <div style='font-size:1.1em; color:#fff;'>Active Sensors</div>
                <div style='font-size:2.2em; font-weight:700; margin-top:0.2em;'>142</div>
            </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown("""
            <div style='text-align:center;'>
                <div style='font-size:1.1em; color:#fff;'>Recent Landslides</div>
                <div style='font-size:1.3em; font-weight:700; margin-top:0.2em;'>⚠️ 2 Major & 6 Minor (last 30 days)</div>
            </div>
        """, unsafe_allow_html=True)
    with col4:
        st.markdown("""
            <a href='?alerts_modal=1' style='text-decoration:none; color:inherit;'>
                <div style='text-align:center;'>
                    <div style='font-size:1.1em; color:#fff;'>Active Alerts</div>
                    <div style='font-size:2.2em; font-weight:700; margin-top:0.2em;'><span class='siren-emoji'>🚨</span> 3</div>
                </div>
            </a>
        """, unsafe_allow_html=True)
    st.markdown("---")
    st.subheader("Live Rainfall Map (Sikkim & NE Region)")
    st.info("The live rainfall map is best viewed on the official IMD website due to access restrictions on direct images. Click the button below to view the latest map.")
    st.markdown(
        '<a href="https://mausam.imd.gov.in/responsive/rainfallinformation.php" target="_blank"><button style="background-color:#1976d2;color:white;padding:10px 20px;border:none;border-radius:5px;font-size:1em;cursor:pointer;">View Live Rainfall Map on IMD</button></a>',
        unsafe_allow_html=True
    )
    st.markdown("---")
    st.subheader("Landslide News Ticker (Sikkim)")
    news_feed = feedparser.parse("https://news.google.com/rss/search?q=Sikkim+landslide&hl=en-IN&gl=IN&ceid=IN:en")
    if news_feed.entries:
        headlines = [entry.title for entry in news_feed.entries[:5]]
        st.markdown("<marquee behavior='scroll' direction='left' style='color:#b22222;font-size:1.1em;'>" +
                    " | ".join(headlines) + "</marquee>", unsafe_allow_html=True)
    else:
        st.info("No recent landslide news found for Sikkim.")
    st.markdown("---")
    st.subheader("Satellite & Weather")
    st.info("Explore the latest official satellite maps for Sikkim from ISRO Bhuvan and NASA Worldview.")
    st.markdown(
        '<a href="https://bhuvan-app1.nrsc.gov.in/bhuvan2d/bhuvan/bhuvan2d.php" target="_blank">'
        '<button style="background-color:#1976d2;color:white;padding:10px 20px;border:none;border-radius:5px;font-size:1em;cursor:pointer;">View Sikkim Satellite Map (ISRO Bhuvan)</button></a>',
        unsafe_allow_html=True
    )
    st.markdown(
        '<a href="https://worldview.earthdata.nasa.gov/?v=87.5,27.0,89.0,28.5&t=2024-07-20-T00%3A00%3A00Z" target="_blank">'
        '<button style="background-color:#388e3c;color:white;padding:10px 20px;border:none;border-radius:5px;font-size:1em;cursor:pointer;margin-top:10px;">View Sikkim Satellite Map (NASA Worldview)</button></a>',
        unsafe_allow_html=True
    )
    st.markdown("---")
    st.subheader("Live Map of Sikkim (Landslide Zones & Sensors)")
    sikkim_center = [27.533, 88.512]
    m = folium.Map(location=sikkim_center, zoom_start=8, tiles="cartodbpositron")
    
    # Multiple smaller landslide-prone zones with their own sensors
    landslide_zones = [
        {
            "name": "Gangtok North Zone",
            "locations": [[27.58, 88.50], [27.62, 88.52], [27.60, 88.54], [27.56, 88.52]],
            "color": "red",
            "risk": "High",
            "sensors": [
                {"lat": 27.59, "lng": 88.51, "id": "GN-01", "status": "Active"},
                {"lat": 27.61, "lng": 88.53, "id": "GN-02", "status": "Active"},
                {"lat": 27.57, "lng": 88.53, "id": "GN-03", "status": "Warning"}
            ]
        },
        {
            "name": "Namchi South Zone",
            "locations": [[27.45, 88.45], [27.49, 88.47], [27.47, 88.49], [27.43, 88.47]],
            "color": "orange",
            "risk": "Moderate",
            "sensors": [
                {"lat": 27.46, "lng": 88.46, "id": "NS-01", "status": "Active"},
                {"lat": 27.48, "lng": 88.48, "id": "NS-02", "status": "Active"},
                {"lat": 27.44, "lng": 88.48, "id": "NS-03", "status": "Active"}
            ]
        },
        {
            "name": "Mangan East Zone",
            "locations": [[27.65, 88.58], [27.69, 88.60], [27.67, 88.62], [27.63, 88.60]],
            "color": "red",
            "risk": "High",
            "sensors": [
                {"lat": 27.66, "lng": 88.59, "id": "ME-01", "status": "Alert"},
                {"lat": 27.68, "lng": 88.61, "id": "ME-02", "status": "Active"},
                {"lat": 27.64, "lng": 88.61, "id": "ME-03", "status": "Warning"}
            ]
        },
        {
            "name": "Pelling West Zone",
            "locations": [[27.40, 88.35], [27.44, 88.37], [27.42, 88.39], [27.38, 88.37]],
            "color": "yellow",
            "risk": "Low",
            "sensors": [
                {"lat": 27.41, "lng": 88.36, "id": "PW-01", "status": "Active"},
                {"lat": 27.43, "lng": 88.38, "id": "PW-02", "status": "Active"}
            ]
        },
        {
            "name": "Jorethang Central Zone",
            "locations": [[27.52, 88.42], [27.56, 88.44], [27.54, 88.46], [27.50, 88.44]],
            "color": "orange",
            "risk": "Moderate",
            "sensors": [
                {"lat": 27.53, "lng": 88.43, "id": "JC-01", "status": "Active"},
                {"lat": 27.55, "lng": 88.45, "id": "JC-02", "status": "Warning"},
                {"lat": 27.51, "lng": 88.45, "id": "JC-03", "status": "Active"}
            ]
        },
        {
            "name": "Ravangla Valley Zone",
            "locations": [[27.48, 88.52], [27.52, 88.54], [27.50, 88.56], [27.46, 88.54]],
            "color": "green",
            "risk": "Low",
            "sensors": [
                {"lat": 27.49, "lng": 88.53, "id": "RV-01", "status": "Active"},
                {"lat": 27.51, "lng": 88.55, "id": "RV-02", "status": "Active"}
            ]
        }
    ]
    
    # Add zones and their sensors to the map
    for zone in landslide_zones:
        # Add zone polygon
        folium.Polygon(
            locations=zone["locations"],
            color=zone["color"],
            fill=True,
            fill_opacity=0.2,
            popup=f"{zone['name']}<br>Risk Level: {zone['risk']}<br>Sensors: {len(zone['sensors'])}"
        ).add_to(m)
        
        # Add sensors for this zone
        for sensor in zone["sensors"]:
            # Choose icon color based on sensor status
            if sensor["status"] == "Alert":
                icon_color = "red"
                icon_type = "exclamation-sign"
            elif sensor["status"] == "Warning":
                icon_color = "orange"
                icon_type = "warning-sign"
            else:
                icon_color = "green"
                icon_type = "ok-sign"
            
            folium.Marker(
                location=[sensor["lat"], sensor["lng"]],
                icon=folium.Icon(color=icon_color, icon=icon_type),
                popup=f"<b>{sensor['id']}</b><br>Zone: {zone['name']}<br>Status: {sensor['status']}<br>Risk: {zone['risk']}"
            ).add_to(m)
    
    st_folium(m, width=700, height=450)

# --- Landslide Prediction ---
elif page == "Landslide Prediction":
    colored_header(
        label="Landslide Prediction",
        description="Predict landslide scenarios using AI and environmental parameters.",
        color_name="violet-70"
    )
    st.write("\nAdjust parameters and click 'Predict' to view results.")
    # Prediction form and logic
    with stylable_container(key="sim-controls", css_styles="background: #f0f4fa; border-radius: 12px; padding: 1.5em; margin-bottom: 1em;"):
        with st.form("simulation_form"):
            col1, col2 = st.columns(2)
            with col1:
                rainfall = st.slider("Rainfall (mm/hr)", 0, 200, 50, help="Total rainfall intensity in the area.")
                slope = st.slider("Slope (degrees)", 0, 90, 30, help="Steepness of the terrain.")
            with col2:
                soil_type = st.selectbox("Soil Type", ["Clay", "Silt", "Sand", "Gravel"], help="Soil composition at the site.")
                vegetation = st.selectbox("Vegetation Cover", ["Dense", "Moderate", "Sparse", "None"], help="Vegetation density.")
            submitted = st.form_submit_button("Predict")
    # Reset button
    if 'emulation_result' in st.session_state:
        if st.button("Reset Prediction", key="reset_prediction_btn"):
            del st.session_state['emulation_result']
            st.rerun()
    # Run prediction and store results
    if submitted:
        with st.spinner("Running AI prediction and visualizing real-world risk progression..."):
            soil_factor = {"Clay": 0.9, "Silt": 0.7, "Sand": 0.5, "Gravel": 0.3}[soil_type]
            veg_factor = {"Dense": 0.2, "Moderate": 0.4, "Sparse": 0.7, "None": 1.0}[vegetation]
            rainfall_effect = math.log1p(rainfall) / math.log1p(200)
            slope_effect = (slope/90)**1.5
            interaction = (rainfall/200) * (slope/90) * soil_factor * veg_factor
            risk_score = 0.35*rainfall_effect + 0.25*slope_effect + 0.2*soil_factor + 0.1*veg_factor + 0.1*interaction
            risk_level = "Low"
            if risk_score > 0.7:
                risk_level = "High"
            elif risk_score > 0.4:
                risk_level = "Moderate"
            st.session_state['emulation_result'] = {
                "rainfall": rainfall,
                "slope": slope,
                "soil_type": soil_type,
                "vegetation": vegetation,
                "risk_score": risk_score,
                "risk_level": risk_level,
                "rainfall_effect": rainfall_effect,
                "slope_effect": slope_effect,
                "soil_factor": soil_factor,
                "veg_factor": veg_factor,
                "interaction": interaction
            }
            st.rerun()
    # Show results if available
    if 'emulation_result' in st.session_state:
        res = st.session_state['emulation_result']
        # Choose icon and color for risk level
        risk_icon = {'Low': '🟢', 'Moderate': '🟠', 'High': '🔴'}[res['risk_level']]
        risk_color = {'Low': '#43a047', 'Moderate': '#ffa726', 'High': '#e53935'}[res['risk_level']]
        risk_text = {
            'Low': 'Low — Conditions are generally safe, but stay alert during heavy rain.',
            'Moderate': 'Moderate — Caution advised. Landslides are possible, especially on steep slopes or after heavy rain.',
            'High': 'High — Danger! Landslides are likely. Avoid travel and follow local advisories.'
        }[res['risk_level']]
        advice = {
            'Low': 'Stay aware of weather updates. No immediate action needed.',
            'Moderate': 'Avoid unnecessary travel in hilly areas. Watch for local warnings.',
            'High': 'Move to safer ground if advised. Avoid all travel in landslide-prone zones.'
        }[res['risk_level']]
        st.markdown(f"""
        <div style='padding:2em; border-radius:20px; background: linear-gradient(120deg, #e0c3fc 0%, #8ec5fc 100%); margin-bottom:1.5em; box-shadow:0 4px 24px #0002;'>
            <div style='display:flex;align-items:center;gap:0.7em;'>
                <span style='font-size:2.2em;'>🏔️</span>
                <span style='font-size:2em;font-weight:700;color:black;text-shadow:0 2px 8px #0001;'>Landslide Prediction Result</span>
            </div>
            <div style='margin-top:1.2em;margin-bottom:0.7em;'>
                <span style='font-size:1.3em;font-weight:600;color:black;'>Risk Level:</span>
                <span style='font-size:1.3em;font-weight:700;color:{risk_color};margin-left:0.2em;'>{res['risk_level']}</span>
                <span style='font-size:2em;margin-left:0.3em;'>{risk_icon}</span>
            </div>
            <div style='font-size:1.1em;color:black;margin-bottom:1em;'>{risk_text}</div>
            <div style='font-size:1.1em;color:black;margin-bottom:0.7em;'>
                <b>Risk Score:</b> {res['risk_score']:.2f} <span style='font-size:0.9em;color:#444;'>(0–0.4 Low, 0.4–0.7 Moderate, 0.7+ High)</span>
            </div>
            <div style='font-size:1.1em;color:black;margin-bottom:0.7em;'>
                <span style='font-size:1.2em;'>🌧️</span> <b>Rainfall:</b> {res['rainfall']} mm/hr &nbsp;|
                <span style='font-size:1.2em;'>🏔️</span> <b>Slope:</b> {res['slope']}°
            </div>
            <div style='font-size:1.1em;color:black;margin-bottom:1.2em;'>
                <span style='font-size:1.2em;'>🪨</span> <b>Soil Type:</b> {res['soil_type']} &nbsp;|
                <span style='font-size:1.2em;'>🌳</span> <b>Vegetation:</b> {res['vegetation']}
            </div>
            <div style='background:#fff8;border-radius:12px;padding:1em 1.2em;margin-bottom:0.7em;'>
                <b style='color:black;'>What should you do?</b><br>
                <span style='color:black;'>{advice}</span>
            </div>
        </div>
        """, unsafe_allow_html=True)
        with st.expander("See risk explanation"):
            st.markdown(f"""
            **Risk Factors:**
            - **Rainfall:** {res['rainfall']} mm/hr (effect: {res['rainfall_effect']:.2f})
            - **Slope:** {res['slope']}° (effect: {res['slope_effect']:.2f})
            - **Soil Type:** {res['soil_type']} (factor: {res['soil_factor']})
            - **Vegetation:** {res['vegetation']} (factor: {res['veg_factor']})
            - **Interaction:** {res['interaction']:.2f}
            
            **Formula:**
            `risk_score = 0.35*rainfall_effect + 0.25*slope_effect + 0.2*soil_factor + 0.1*veg_factor + 0.1*interaction`
            """)
        # Show map with risk marker (using folium)
        sikkim_center = [27.533, 88.512]
        m = folium.Map(location=sikkim_center, zoom_start=8, tiles="cartodbpositron")
        color = {"Low": "green", "Moderate": "orange", "High": "red"}[res['risk_level']]
        folium.CircleMarker(
            location=sikkim_center,
            radius=30,
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.4,
            popup=f"Risk: {res['risk_level']}"
        ).add_to(m)
        st_folium(m, width=700, height=450)
        # Landslide Progression
        st.write("#### Landslide Progression")
        n_steps = 5
        impact_radii = [30 + 10*i for i in range(n_steps)]
        for i, r in enumerate(impact_radii):
            m2 = folium.Map(location=sikkim_center, zoom_start=8, tiles="cartodbpositron")
            folium.CircleMarker(
                location=sikkim_center,
                radius=r,
                color=color,
                fill=True,
                fill_color=color,
                fill_opacity=0.2 + 0.15*i,
                popup=f"Progression Step {i+1}"
            ).add_to(m2)
            st_folium(m2, width=700, height=450)
            if i < n_steps-1:
                time.sleep(0.3)
        st.success("Emulation complete: The above visualization shows the potential spread/impact zone of a landslide under the selected scenario.")
    else:
        st.info("Adjust parameters and click 'Predict' to view results.")

# --- Detection & Warning ---
elif page == "Detection & Warning":
    colored_header(
        label="Detection & Early Warning",
        description="Real-time detection and early warning from sensors, drones, and satellites.",
        color_name="red-70"
    )
    st.write("### Live Sensor Data")
    # Use session state for sensors
    if "sensors" not in st.session_state:
        st.session_state.sensors = get_initial_sensors()
    sensor_locations = [[s["Lat"], s["Lon"]] for s in st.session_state.sensors]
    # Simulate sensor data
    np.random.seed(int(time.time()) % 10000)
    sensor_data = []
    for i, loc in enumerate(sensor_locations):
        rainfall = np.random.uniform(10, 180)
        soil_moisture = np.random.uniform(0.2, 0.9)
        vibration = np.random.uniform(0, 1)
        # Simple risk score
        risk = 0.5*rainfall/200 + 0.3*soil_moisture + 0.2*vibration
        status = "Normal"
        if risk > 0.7:
            status = "High Risk"
        elif risk > 0.4:
            status = "Moderate"
        sensor_data.append({
            "Sensor": f"S{i+1}",
            "Lat": loc[0],
            "Lon": loc[1],
            "Rainfall (mm/hr)": f"{rainfall:.1f}",
            "Soil Moisture": f"{soil_moisture:.2f}",
            "Vibration": f"{vibration:.2f}",
            "Risk Score": f"{risk:.2f}",
            "Status": status
        })
    df = pd.DataFrame(sensor_data)
    st.dataframe(df, use_container_width=True)
    # Visual alerts
    if (df["Status"] == "High Risk").any():
        st.error("🚨 High risk detected! Immediate action required at highlighted sensors.")
    elif (df["Status"] == "Moderate").any():
        st.warning("⚠️ Moderate risk detected at some sensors.")
    else:
        st.success("All sensors normal.")
    # Map with colored markers (Pydeck version)
    st.write("### Sensor Map (Risk Levels)")
    import pydeck as pdk
    # Refined sensor distribution: cluster around real Sikkim towns and landslide-prone areas
    np.random.seed(42)
    n_sensors = 142
    # Real Sikkim towns and landslide-prone areas (lat, lon)
    cluster_centers = [
        (27.3314, 88.6138),  # Gangtok
        (27.4906, 88.5267),  # Mangan
        (27.2986, 88.6065),  # Namchi
        (27.1800, 88.3717),  # Ravangla
        (27.1751, 88.2436),  # Jorethang
        (27.1807, 88.5286),  # Rangpo
        (27.3850, 88.6167),  # Dikchu
        (27.3833, 88.6167),  # Singtam
        (27.3167, 88.6167),  # Pakyong
        (27.3667, 88.6167),  # Chungthang
        (27.4333, 88.6167),  # Dzongu
        (27.3667, 88.6167),  # Yuksom
        (27.2833, 88.6167),  # Gyalshing
        (27.3167, 88.6167),  # Soreng
        (27.3667, 88.6167),  # Dentam
    ]
    n_clusters = len(cluster_centers)
    sensors_per_cluster = n_sensors // n_clusters
    sensor_lats = []
    sensor_lons = []
    for lat_c, lon_c in cluster_centers:
        for _ in range(sensors_per_cluster):
            # Add small random offset to cluster center
            lat = lat_c + np.random.normal(0, 0.03)
            lon = lon_c + np.random.normal(0, 0.03)
            # Keep within Sikkim bounds
            lat = np.clip(lat, 27.2, 28.1)
            lon = np.clip(lon, 88.0, 89.0)
            sensor_lats.append(lat)
            sensor_lons.append(lon)
    # Fill any remaining sensors randomly within Sikkim
    while len(sensor_lats) < n_sensors:
        lat = np.random.uniform(27.2, 28.1)
        lon = np.random.uniform(88.0, 89.0)
        sensor_lats.append(lat)
        sensor_lons.append(lon)
    risk_levels = np.random.choice(["Normal", "Moderate", "High Risk"], n_sensors, p=[0.6, 0.3, 0.1])
    sensor_ids = [f"S{i+1}" for i in range(n_sensors)]
    rainfall = np.random.uniform(10, 180, n_sensors)
    soil_moisture = np.random.uniform(0.2, 0.9, n_sensors)
    vibration = np.random.uniform(0, 1, n_sensors)
    risk_scores = np.round(np.random.uniform(0, 1, n_sensors), 2)
    df = pd.DataFrame({
        "Sensor": sensor_ids,
        "Lat": sensor_lats,
        "Lon": sensor_lons,
        "Rainfall (mm/hr)": np.round(rainfall, 1),
        "Soil Moisture": np.round(soil_moisture, 2),
        "Vibration": np.round(vibration, 2),
        "Risk Score": risk_scores,
        "Status": risk_levels
    })
    # Prepare data for pydeck
    sensor_pydeck_data = df.copy()
    sensor_pydeck_data["lat"] = sensor_pydeck_data["Lat"].astype(float)
    sensor_pydeck_data["lon"] = sensor_pydeck_data["Lon"].astype(float)
    color_map = {"Normal": [34, 197, 94], "Moderate": [255, 167, 38], "High Risk": [229, 57, 53]}
    sensor_pydeck_data["color"] = sensor_pydeck_data["Status"].map(color_map)
    # Add jitter/offsets for sensors with nearly identical locations
    def add_jitter(lat, lon, existing_coords, jitter_m=0.002):
        # If this lat/lon is already in existing_coords, add a small random offset
        count = existing_coords.get((lat, lon), 0)
        if count > 0:
            angle = np.random.uniform(0, 2 * np.pi)
            lat += np.cos(angle) * jitter_m * count
            lon += np.sin(angle) * jitter_m * count
        existing_coords[(lat, lon)] = count + 1
        return lat, lon, existing_coords[(lat, lon)]
    # Apply jitter and count for overlapping sensors
    existing_coords = {}
    jittered_lats = []
    jittered_lons = []
    loc_counts = []
    for lat, lon in zip(sensor_pydeck_data["lat"], sensor_pydeck_data["lon"]):
        jlat, jlon, count = add_jitter(lat, lon, existing_coords)
        jittered_lats.append(jlat)
        jittered_lons.append(jlon)
        loc_counts.append(count)
    sensor_pydeck_data["jlat"] = jittered_lats
    sensor_pydeck_data["jlon"] = jittered_lons
    sensor_pydeck_data["loc_count"] = loc_counts
    # ScatterplotLayer for colored circles (smaller radius)
    scatter_layer = pdk.Layer(
        "ScatterplotLayer",
        data=sensor_pydeck_data,
        get_position='[jlon, jlat]',
        get_color="color",
        get_radius=2000,
        pickable=True,
        auto_highlight=True,
    )
    # TextLayer for sensor IDs
    text_layer = pdk.Layer(
        "TextLayer",
        data=sensor_pydeck_data,
        get_position='[jlon, jlat]',
        get_text='Sensor',
        get_color=[0, 0, 0],
        get_size=16,
        get_alignment_baseline="bottom"
    )
    view_state = pdk.ViewState(
        latitude=27.533,
        longitude=88.512,
        zoom=8,
        pitch=0
    )
    tooltip = {
        "html": "<b>Sensor:</b> {Sensor}<br>"
                "<b>Status:</b> {Status}<br>"
                "<b>Rainfall:</b> {Rainfall (mm/hr)}<br>"
                "<b>Soil Moisture:</b> {Soil Moisture}<br>"
                "<b>Vibration:</b> {Vibration}<br>"
                "<b>Risk Score:</b> {Risk Score}<br>"
                "<b>Sensors at this location:</b> {loc_count}",
        "style": {"backgroundColor": "#fff", "color": "#111", "fontSize": "1em"}
    }
    st.pydeck_chart(
        pdk.Deck(
            layers=[scatter_layer, text_layer],
            initial_view_state=view_state,
            tooltip=tooltip,
            map_style=None  # Use the default OpenStreetMap style
        ),
        use_container_width=True
    )

# --- Risk Identification & Mitigation ---
elif page == "Risk Identification & Mitigation":
    colored_header(
        label="Risk Identification & Mitigation",
        description="Explore historical landslide data, sensor health, and more.",
        color_name="green-70"
    )
    st.write("### Historical Landslide Events")
    df_events = get_historical_events()
    # Set event dates to future intervals: 12h, 24h, 48h, 1w, 2w, 3w from today
    future_offsets = [timedelta(hours=12), timedelta(hours=24), timedelta(hours=48), timedelta(weeks=1), timedelta(weeks=2), timedelta(weeks=3)]
    today = datetime.now()
    n_events = len(df_events)
    future_dates = [today + future_offsets[i % len(future_offsets)] for i in range(n_events)]
    df_events["Date"] = future_dates
    # Add mitigation plan and time frame based on risk/severity
    mitigation_plan = {
        "High": ("Immediate slope stabilization, evacuation, install early warning sensors", "Immediate (0–2 days)"),
        "Moderate": ("Drainage improvement, vegetation planting, community awareness", "Within 1 week"),
        "Low": ("Regular monitoring, maintain drainage, periodic drills", "Within 1 month")
    }
    df_events["Mitigation Plan"] = df_events["Severity"].map(lambda s: mitigation_plan[s][0])
    df_events["Time Frame"] = df_events["Severity"].map(lambda s: mitigation_plan[s][1])
    # Filter by date
    min_date = df_events["Date"].min().date()
    max_date = df_events["Date"].max().date()
    date_range = st.slider("Select date range", min_value=min_date, max_value=max_date, value=(min_date, max_date), format="%Y-%m-%d")
    filtered = df_events[(df_events["Date"].dt.date >= date_range[0]) & (df_events["Date"].dt.date <= date_range[1])]
    # Show table with mitigation info
    st.dataframe(filtered.sort_values("Date", ascending=False)[["Date", "Latitude", "Longitude", "Severity", "Impact Score", "Mitigation Plan", "Time Frame"]], use_container_width=True)
    # Timeline chart
    st.write("#### Landslide Events Timeline")
    fig = px.scatter(filtered, x="Date", y="Impact Score", color="Severity", hover_data=["Latitude", "Longitude", "Mitigation Plan", "Time Frame"],
                     title="Landslide Events Over Time", height=300)
    st.plotly_chart(fig, use_container_width=True)
    # Map of historical events with mitigation info
    st.write("#### Potential Landslides & Risks")
    m = folium.Map(location=[27.533, 88.512], zoom_start=8, tiles="cartodbpositron")
    color_map = {"Low": "green", "Moderate": "orange", "High": "red"}
    for _, row in filtered.iterrows():
        folium.CircleMarker(
            location=[row["Latitude"], row["Longitude"]],
            radius=8,
            color=color_map[row["Severity"]],
            fill=True,
            fill_color=color_map[row["Severity"]],
            fill_opacity=0.5,
            popup=(f"<b>Date:</b> {row['Date'].strftime('%Y-%m-%d')}<br>"
                   f"<b>Severity:</b> {row['Severity']}<br>"
                   f"<b>Impact:</b> {row['Impact Score']}<br>"
                   f"<b>Mitigation:</b> {row['Mitigation Plan']}<br>"
                   f"<b>Time Frame:</b> {row['Time Frame']}")
        ).add_to(m)
    st_folium(m, width=700, height=450)
    # Show legend immediately below the map
    st.markdown(
        '''
        <div style="width: 350px; background: #444; border:2px solid #888; border-radius:8px; padding: 16px; margin-top: 10px; font-size:18px; font-weight:700; color:#fff;">
            <span style='color:#fff; font-size:22px;'><b>Risk Level Legend</b></span><br>
            <span style='color:lime; font-size:20px;'>●</span> <span style='color:#fff;'>Low</span><br>
            <span style='color:orange; font-size:20px;'>●</span> <span style='color:#fff;'>Moderate</span><br>
            <span style='color:red; font-size:20px;'>●</span> <span style='color:#fff;'>High</span>
        </div>
        ''',
        unsafe_allow_html=True
    )

# --- Chat Assistant ---
elif page == "Chat Assistant":
    colored_header(
        label="Chat Assistant",
        description="Ask questions, navigate the app, and get quick help.",
        color_name="blue-70"
    )
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = [
            {"role": "assistant", "content": "Hi! I can help you navigate: say 'go to live dashboard', 'open prediction', 'open detection', 'open risk', or 'open admin'."}
        ]
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])
    user_input = st.chat_input("Type your message…")
    def navigate_to(target_page: str):
        st.session_state.nav_page = target_page
        st.rerun()
    if user_input:
        st.session_state.chat_history.append({"role": "user", "content": user_input})
        lower = user_input.strip().lower()
        response = None
        # Navigation intents
        if "go to" in lower or "open" in lower or "show" in lower:
            if "live" in lower:
                response = "Opening Live Dashboard."
                st.session_state.chat_history.append({"role": "assistant", "content": response})
                navigate_to("Live Dashboard")
            elif "prediction" in lower:
                response = "Opening Landslide Prediction."
                st.session_state.chat_history.append({"role": "assistant", "content": response})
                navigate_to("Landslide Prediction")
            elif "detection" in lower or "warning" in lower:
                response = "Opening Detection & Warning."
                st.session_state.chat_history.append({"role": "assistant", "content": response})
                navigate_to("Detection & Warning")
            elif "risk" in lower or "mitigation" in lower:
                response = "Opening Risk Identification & Mitigation."
                st.session_state.chat_history.append({"role": "assistant", "content": response})
                navigate_to("Risk Identification & Mitigation")
            elif "admin" in lower or "settings" in lower:
                response = "Opening Admin & Settings."
                st.session_state.chat_history.append({"role": "assistant", "content": response})
                navigate_to("Admin/Settings")
        if response is None:
            if "help" in lower:
                response = (
                    "You can ask me to navigate pages (live, prediction, detection, risk, admin), "
                    "summarize features, or explain what each page does."
                )
            elif "what" in lower and ("do" in lower or "this app" in lower or "features" in lower):
                response = (
                    "This app provides: Live Dashboard, AI-based Landslide Prediction, Detection & Early Warning, "
                    "Risk Identification & Mitigation, and Admin tools for managing sensors."
                )
            else:
                response = (
                    "I can help you navigate and answer basic questions about this system. Try: 'open prediction' or 'go to risk'."
                )
            st.session_state.chat_history.append({"role": "assistant", "content": response})
            st.rerun()

    st.markdown("---")
    col_a, col_b, col_c, col_d, col_e = st.columns(5)
    with col_a:
        if st.button("Live Dashboard", key="chat_quick_live"):
            navigate_to("Live Dashboard")
    with col_b:
        if st.button("Prediction", key="chat_quick_prediction"):
            navigate_to("Landslide Prediction")
    with col_c:
        if st.button("Detection", key="chat_quick_detection"):
            navigate_to("Detection & Warning")
    with col_d:
        if st.button("Risk & Mitigation", key="chat_quick_risk"):
            navigate_to("Risk Identification & Mitigation")
    with col_e:
        if st.button("Admin", key="chat_quick_admin"):
            navigate_to("Admin/Settings")

# --- Admin/Settings ---
elif page == "Admin/Settings":
    colored_header(
        label="Admin & Settings",
        description="Manage sensors, configure alerts, and download reports.",
        color_name="gray-70"
    )
    st.write("### Sensor Management")
    # Use session state for sensors
    if "sensors" not in st.session_state:
        st.session_state.sensors = get_initial_sensors()
    sensors = st.session_state.sensors
    df_sensors = pd.DataFrame(sensors)
    st.dataframe(df_sensors, use_container_width=True)
    st.markdown("---")
    st.write("#### Add New Sensor")
    with st.form("add_sensor_form"):
        new_id = st.text_input("Sensor ID", value=f"S{len(sensors)+1}")
        new_lat = st.number_input("Latitude", value=27.55, format="%.5f")
        new_lon = st.number_input("Longitude", value=88.52, format="%.5f")
        new_status = st.selectbox("Status", ["Active", "Inactive", "Maintenance"])
        add_submitted = st.form_submit_button("Add Sensor")
    if add_submitted:
        # Input validation
        if not new_id or any(s["ID"] == new_id for s in sensors):
            st.error("Sensor ID must be unique and non-empty.")
        elif not (27.2 <= new_lat <= 28.0 and 88.0 <= new_lon <= 89.0):
            st.error("Latitude/Longitude must be within Sikkim's bounds.")
        else:
            st.session_state.sensors.append({"ID": new_id, "Lat": new_lat, "Lon": new_lon, "Status": new_status})
            st.success(f"Sensor {new_id} added.")
            st.rerun()
    st.markdown("---")
    st.write("#### Remove Sensor")
    if sensors:
        remove_id = st.selectbox("Select sensor to remove", [s["ID"] for s in sensors])
        if st.button("Remove Selected Sensor", key="remove_sensor_btn"):
            st.session_state.sensors = [s for s in st.session_state.sensors if s["ID"] != remove_id]
            st.success(f"Sensor {remove_id} removed.")
            st.rerun()
    else:
        st.info("No sensors to remove.")
    st.markdown("---")
    st.write("#### Update Sensor Status/Location")
    if sensors:
        update_id = st.selectbox("Select sensor to update", [s["ID"] for s in sensors], key="update_id")
        sensor_to_update = next((s for s in sensors if s["ID"] == update_id), None)
        if sensor_to_update:
            with st.form("update_sensor_form"):
                upd_lat = st.number_input("Latitude", value=float(sensor_to_update["Lat"]), format="%.5f", key="upd_lat")
                upd_lon = st.number_input("Longitude", value=float(sensor_to_update["Lon"]), format="%.5f", key="upd_lon")
                upd_status = st.selectbox("Status", ["Active", "Inactive", "Maintenance"], index=["Active", "Inactive", "Maintenance"].index(sensor_to_update["Status"]), key="upd_status")
                upd_submit = st.form_submit_button("Update Sensor")
            if upd_submit:
                if not (27.2 <= upd_lat <= 28.0 and 88.0 <= upd_lon <= 89.0):
                    st.error("Latitude/Longitude must be within Sikkim's bounds.")
                else:
                    sensor_to_update["Lat"] = upd_lat
                    sensor_to_update["Lon"] = upd_lon
                    sensor_to_update["Status"] = upd_status
                    st.success(f"Sensor {update_id} updated.")
                    st.rerun()
    else:
        st.info("No sensors to update.")
# --- End of app --- 
st.markdown(
    '''
    <div style="text-align:center; color:#666; font-size:0.95em; margin-top:32px;">
        <hr style="border:none; border-top:1px solid #ddd; margin:0 0 12px 0;" />
        <div><b>Disaster Management System</b></div>
        <div>© 2025 All rights reserved.</div>
    </div>
    ''',
    unsafe_allow_html=True
)
