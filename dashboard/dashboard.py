import os
from datetime import datetime, timedelta, timezone

import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import requests
import streamlit as st

API_URL = os.getenv("FLYONTIME_API_URL", "http://localhost:8000")

AIRPORTS = {
    "LFPG": {"name": "Paris - Charles de Gaulle", "lat": 49.0097, "lon": 2.5479},
    "LFPO": {"name": "Paris - Orly", "lat": 48.7233, "lon": 2.3794},
    "LFLL": {"name": "Lyon - Saint-Exupéry", "lat": 45.7256, "lon": 5.0811},
    "LFMN": {"name": "Nice - Côte d'Azur", "lat": 43.6584, "lon": 7.2159},
    "LFML": {"name": "Marseille - Provence", "lat": 43.4393, "lon": 5.2214},
}

PRIMARY = "#1a56db"
ACCENT = "#0ea5e9"
DANGER = "#dc2626"
WARNING = "#d97706"
SUCCESS = "#16a34a"
BG = "#0f172a"
CARD_BG = "#1e293b"
TEXT_MUTED = "#94a3b8"

st.set_page_config(page_title="FlyOnTime — Prévision des retards", layout="wide", page_icon="✈️")

st.markdown(f"""
    <style>
    .stApp {{ background-color: {BG}; }}
    .block-container {{ padding-top: 2rem; padding-bottom: 2rem; }}
    h1, h2, h3, p, span, label {{ color: #e2e8f0 !important; }}
    .fot-card {{
        background-color: {CARD_BG};
        border-radius: 14px;
        padding: 20px 24px;
        border: 1px solid #334155;
    }}
    .fot-header {{
        display: flex;
        align-items: center;
        gap: 14px;
        margin-bottom: 4px;
    }}
    .fot-badge {{
        background: linear-gradient(135deg, {PRIMARY}, {ACCENT});
        color: white;
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.03em;
    }}
    .fot-footer {{
        text-align: center;
        color: {TEXT_MUTED};
        font-size: 0.8rem;
        margin-top: 40px;
        padding-top: 16px;
        border-top: 1px solid #334155;
    }}
    [data-testid="stMetric"] {{
        background-color: {CARD_BG};
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 14px 18px;
    }}
    [data-testid="stSidebar"] {{ background-color: {CARD_BG}; }}
    </style>
    """, unsafe_allow_html=True)

# ------------------------------------------------------------------
# En-tête
# ------------------------------------------------------------------
st.markdown(f"""
    <div class="fot-header">
        <span style="font-size: 2.2rem;">✈️</span>
        <div>
            <div style="font-size: 1.8rem; font-weight: 700; line-height: 1.1;">FlyOnTime</div>
            <div style="color: {TEXT_MUTED}; font-size: 0.95rem;">
                Prévision du retard des vols commerciaux — jusqu'à 72h à l'avance
            </div>
        </div>
        <span class="fot-badge">MLOps · XGBoost · FastAPI</span>
    </div>
    <br>
    """, unsafe_allow_html=True)


@st.cache_data(ttl=60)
def check_api_health():
    try:
        r = requests.get(f"{API_URL}/health", timeout=5)
        r.raise_for_status()
        return r.json()
    except requests.exceptions.RequestException:
        return None


health = check_api_health()

# ------------------------------------------------------------------
# Sidebar — paramètres du vol
# ------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🕹️ Paramètres du vol")

    if health is None:
        st.error("⚠️ API injoignable.")
        st.caption("Vérifie que le service est démarré (voir procédure de réveil si Render free tier).")
    elif health.get("status") != "ok":
        st.warning("⏳ API en cours de démarrage (chargement modèle/cache)...")
    else:
        st.success("✅ API connectée")
        st.caption(f"Cache du {health.get('cache_refreshed_at', 'inconnu')[:19].replace('T', ' ')} UTC")

    st.markdown("---")

    icao = st.selectbox(
        "Aéroport",
        list(AIRPORTS.keys()),
        format_func=lambda code: f"{code} — {AIRPORTS[code]['name']}",
    )
    flight_type = st.radio(
        "Type de mouvement", ["departure", "arrival"],
        format_func=lambda t: "🛫 Départ" if t == "departure" else "🛬 Arrivée",
        horizontal=True,
    )
    airline = st.text_input("Compagnie aérienne", value="Air France")

    destination_icao = None
    if flight_type == "departure":
        destination_icao = st.text_input("Destination (code OACI, optionnel)", value="").strip().upper() or None

    default_dt = datetime.now(timezone.utc) + timedelta(hours=24)
    pred_date = st.date_input("Date du vol", value=default_dt.date())
    pred_time = st.time_input("Heure du vol (UTC)", value=default_dt.time())

    predict_clicked = st.button("🔮 Prédire le retard", type="primary", use_container_width=True)

# ------------------------------------------------------------------
# Carte des aéroports couverts
# ------------------------------------------------------------------
map_col, gauge_col = st.columns([1.3, 1])

with map_col:
    st.markdown("#### 🗺️ Réseau couvert")
    df_airports = pd.DataFrame([
        {"icao": code, **info, "selected": "Sélectionné" if code == icao else "Aéroport couvert"}
        for code, info in AIRPORTS.items()
    ])
    fig_map = px.scatter_map(
        df_airports, lat="lat", lon="lon", hover_name="name", text="icao",
        color="selected",
        color_discrete_map={"Sélectionné": ACCENT, "Aéroport couvert": "#475569"},
        zoom=4.3, height=340,
    )
    fig_map.update_traces(marker=dict(size=22))
    fig_map.update_layout(
        map=dict(style="dark", center=dict(lat=46.5, lon=2.5)),
        margin=dict(l=0, r=0, t=0, b=0),
        paper_bgcolor=CARD_BG,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, font=dict(color="#e2e8f0")),
    )
    st.plotly_chart(fig_map, use_container_width=True, config={"displayModeBar": False})

# ------------------------------------------------------------------
# Zone de résultat (jauge + KPIs)
# ------------------------------------------------------------------
def delay_gauge(delay: float) -> go.Figure:
    if delay <= 15:
        color = SUCCESS
    elif delay <= 30:
        color = WARNING
    else:
        color = DANGER
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=delay,
        number={"suffix": " min", "font": {"size": 40, "color": "#e2e8f0"}},
        gauge={
            "axis": {"range": [-15, 90], "tickcolor": "#e2e8f0"},
            "bar": {"color": color},
            "bgcolor": CARD_BG,
            "steps": [
                {"range": [-15, 15], "color": "#14532d"},
                {"range": [15, 30], "color": "#78350f"},
                {"range": [30, 90], "color": "#7f1d1d"},
            ],
            "threshold": {"line": {"color": "white", "width": 2}, "thickness": 0.8, "value": delay},
        },
    ))
    fig.update_layout(height=300, margin=dict(l=20, r=20, t=20, b=0), paper_bgcolor=CARD_BG, font=dict(color="#e2e8f0"))
    return fig


with gauge_col:
    st.markdown("#### ⏱️ Retard prédit")
    if predict_clicked:
        scheduled_dt = datetime.combine(pred_date, pred_time, tzinfo=timezone.utc)
        payload = {
            "icao": icao,
            "flight_type": flight_type,
            "scheduled_utc": scheduled_dt.isoformat(),
            "airline": airline,
            "destination_icao": destination_icao,
        }
        try:
            resp = requests.post(f"{API_URL}/predict", json=payload, timeout=15)
        except requests.exceptions.RequestException as e:
            resp = None
            st.error(f"Impossible de contacter l'API : {e}")

        if resp is not None:
            if resp.status_code == 200:
                st.session_state["last_prediction"] = resp.json()
            else:
                try:
                    detail = resp.json().get("detail", resp.text)
                except ValueError:
                    detail = resp.text
                st.error(f"Erreur API ({resp.status_code}) : {detail}")

    if "last_prediction" in st.session_state:
        delay = st.session_state["last_prediction"]["predicted_delay_minutes"]
        st.plotly_chart(delay_gauge(delay), use_container_width=True, config={"displayModeBar": False})
    else:
        st.info("Renseigne les paramètres puis clique sur **Prédire le retard**.")

# ------------------------------------------------------------------
# KPIs + préconisations
# ------------------------------------------------------------------
if "last_prediction" in st.session_state:
    pred = st.session_state["last_prediction"]
    delay = pred["predicted_delay_minutes"]
    scheduled_dt = datetime.fromisoformat(pred["scheduled_utc"].replace("Z", "+00:00"))
    horizon_h = round((scheduled_dt - datetime.now(timezone.utc)).total_seconds() / 3600)

    st.markdown("<br>", unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Aéroport", pred["icao"])
    c2.metric("Type", "Départ" if pred["flight_type"] == "departure" else "Arrivée")
    c3.metric("Horizon", f"{horizon_h}h")
    c4.metric("Vs objectif ponctualité (15 min)", f"{delay - 15:+.0f} min")

    st.markdown("<br>", unsafe_allow_html=True)
    if delay > 30:
        st.error("🚨 **Retard important attendu** — communication proactive aux passagers recommandée, correspondances à risque à vérifier.")
    elif delay > 15:
        st.warning("⚠️ **Léger retard attendu** — à surveiller, pas d'action immédiate nécessaire.")
    else:
        st.success("✅ **Vol dans les temps** — aucune anomalie prévue.")

# ------------------------------------------------------------------
# Historique des prédictions
# ------------------------------------------------------------------
st.markdown("<br>", unsafe_allow_html=True)
st.markdown("#### 📜 Historique des dernières prédictions")

try:
    r = requests.get(f"{API_URL}/predictions/recent", params={"limit": 15}, timeout=10)
    if r.status_code == 200 and r.json():
        df_logs = pd.DataFrame(r.json())
        hist_col, table_col = st.columns([1.3, 1])
        with hist_col:
            fig_hist = px.bar(
                df_logs.sort_values("timestamp"), x="timestamp", y="predicted_delay_minutes",
                color="icao", color_discrete_sequence=px.colors.qualitative.Set2,
            )
            fig_hist.update_layout(
                height=280, margin=dict(l=0, r=0, t=10, b=0),
                paper_bgcolor=CARD_BG, plot_bgcolor=CARD_BG,
                font=dict(color="#e2e8f0"),
                xaxis_title=None, yaxis_title="Retard (min)",
                legend=dict(font=dict(color="#e2e8f0")),
            )
            st.plotly_chart(fig_hist, use_container_width=True, config={"displayModeBar": False})
        with table_col:
            df_display = df_logs.rename(columns={
                "timestamp": "Horodatage", "icao": "Aéroport",
                "predicted_delay_minutes": "Retard (min)", "cause": "Contexte",
            })
            st.dataframe(df_display, use_container_width=True, hide_index=True, height=280)
    else:
        st.caption("Aucun historique disponible pour le moment — lance une première prédiction.")
except requests.exceptions.RequestException:
    st.caption("Historique indisponible (API injoignable).")

# ------------------------------------------------------------------
# Pied de page — signature
# ------------------------------------------------------------------
st.markdown("""
    <div class="fot-footer">
        FlyOnTime — Projet de fin de formation · Ludo · Jedha Bootcamp · Bloc 6 (MLOps)
    </div>
    """, unsafe_allow_html=True)
