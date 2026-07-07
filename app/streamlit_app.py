"""Dashboard Strava Sports Analytics — 4 pages.

Lancement : streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import json
import pathlib
import sys

# Rendre le projet importable (streamlit lance depuis app/).
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from config import settings  # noqa: E402
from src.ml.data import load_ml_frame  # noqa: E402

st.set_page_config(page_title="Strava Analytics", page_icon="🚴", layout="wide")
MODELS = settings.ROOT / "models"


@st.cache_data(show_spinner=False)
def get_data() -> pd.DataFrame:
    df = load_ml_frame()
    df["start_date"] = pd.to_datetime(df["start_date"], errors="coerce")
    return df


@st.cache_resource(show_spinner=False)
def get_model(name: str):
    path = MODELS / name
    return joblib.load(path) if path.exists() else None


def load_stream(activity_id: int) -> dict | None:
    fp = settings.STREAMS_DIR / f"{activity_id}.json"
    if fp.exists():
        return json.loads(fp.read_text(encoding="utf-8"))
    return None


df = get_data()

st.sidebar.title("🚴 Strava Analytics")
page = st.sidebar.radio("Navigation", [
    "Dashboard", "Explorer une séance", "Prédicteur d'effort", "Clusters"])
st.sidebar.caption(f"{len(df)} séances · FTP {settings.FTP} W")


# ── Page 1 : Dashboard ────────────────────────────────────────────────────
if page == "Dashboard":
    st.title("Vue d'ensemble")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Séances", len(df))
    c2.metric("Distance totale", f"{df['distance'].sum()/1000:.0f} km")
    c3.metric("Temps total", f"{df['moving_time'].sum()/3600:.0f} h")
    c4.metric("Dénivelé total", f"{df['elevation_gain'].sum():.0f} m")

    st.subheader("Charge d'entraînement dans le temps")
    ts = df.dropna(subset=["start_date"]).set_index("start_date").sort_index()
    weekly = ts["relative_effort"].resample("W").sum()
    st.plotly_chart(px.area(weekly, labels={"value": "Charge hebdo", "start_date": ""}),
                    use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Répartition par sport")
        st.plotly_chart(px.pie(df, names="sport_type"), use_container_width=True)
    with c2:
        st.subheader("Effort perçu vs TSS")
        st.plotly_chart(px.scatter(df, x="tss_computed", y="relative_effort",
                                    color="sport_type", opacity=0.5),
                        use_container_width=True)


# ── Page 2 : Explorer une séance ──────────────────────────────────────────
elif page == "Explorer une séance":
    st.title("Explorer une séance")
    d = df.dropna(subset=["start_date"]).sort_values("start_date", ascending=False)
    d["label"] = d["start_date"].dt.strftime("%Y-%m-%d") + " · " + d["name"].fillna("")
    choice = st.selectbox("Séance", d["label"].tolist())
    row = d[d["label"] == choice].iloc[0]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Distance", f"{row['distance']/1000:.1f} km")
    c2.metric("NP calculée", f"{row['np_computed']:.0f} W" if pd.notna(row['np_computed']) else "—")
    c3.metric("FC moyenne", f"{row['hr_mean']:.0f} bpm" if pd.notna(row['hr_mean']) else "—")
    c4.metric("TSS", f"{row['tss_computed']:.0f}" if pd.notna(row['tss_computed']) else "—")

    streams = load_stream(int(row["activity_id"]))
    if not streams:
        st.warning("Pas de streams pour cette séance (séance manuelle sans capteur).")
    else:
        def series(key):
            return (streams.get(key) or {}).get("data") or []
        watts, hr, alt = series("watts"), series("heartrate"), series("altitude")
        x = list(range(max(len(watts), len(hr))))
        fig = go.Figure()
        if watts:
            fig.add_trace(go.Scatter(y=watts, name="Puissance (W)", line=dict(color="#e07a1f")))
        if hr:
            fig.add_trace(go.Scatter(y=hr, name="FC (bpm)", yaxis="y2", line=dict(color="#c0392b")))
        fig.update_layout(
            yaxis=dict(title="Puissance (W)"),
            yaxis2=dict(title="FC (bpm)", overlaying="y", side="right"),
            xaxis=dict(title="Temps (s)"), height=450, legend=dict(orientation="h"))
        st.plotly_chart(fig, use_container_width=True)
        if alt:
            st.plotly_chart(px.area(y=alt, labels={"y": "Altitude (m)", "x": "Temps (s)"}),
                            use_container_width=True)


# ── Page 3 : Prédicteur d'effort ──────────────────────────────────────────
elif page == "Prédicteur d'effort":
    st.title("Prédicteur d'effort perçu (relative effort)")
    model = get_model("rpe_model.pkl")
    if model is None:
        st.error("Modèle non entraîné. Lance : python -m src.ml.train_rpe")
    else:
        feats = model["features"]
        med = df[feats].median(numeric_only=True)
        st.caption("Ajuste les métriques clés ; les autres features prennent la médiane du dataset.")
        c1, c2, c3 = st.columns(3)
        inp = med.copy()
        with c1:
            inp["moving_time"] = st.slider("Durée (min)", 10, 360, 90) * 60
            inp["distance"] = st.slider("Distance (km)", 5, 200, 50) * 1000
        with c2:
            inp["np_computed"] = st.slider("NP (W)", 80, 450, 220)
            inp["hr_mean"] = st.slider("FC moyenne (bpm)", 90, 190, 145)
        with c3:
            inp["elevation_gain"] = st.slider("Dénivelé (m)", 0, 3000, 500)
            inp["tss_computed"] = st.slider("TSS", 10, 500, 120)
        X = pd.DataFrame([inp])[feats]
        pred = float(model["pipeline"].predict(X)[0])
        st.metric("Effort perçu estimé", f"{pred:.0f}")
        best = model["metrics"][0]
        st.caption(f"Modèle : {best['modèle']} · R²={best['R2']:.2f} · RMSE={best['RMSE']:.1f}")


# ── Page 4 : Clusters ─────────────────────────────────────────────────────
elif page == "Clusters":
    st.title("Profils de séances (clustering)")
    model = get_model("cluster_model.pkl")
    if model is None:
        st.error("Modèle non entraîné. Lance : python -m src.ml.train_cluster")
    else:
        feats = model["features"]
        d = df.dropna(subset=feats).copy()
        d["cluster"] = model["pipeline"].predict(d[feats]).astype(str)

        from sklearn.decomposition import PCA
        from sklearn.preprocessing import StandardScaler
        coords = PCA(n_components=2, random_state=42).fit_transform(
            StandardScaler().fit_transform(d[feats]))
        d["PC1"], d["PC2"] = coords[:, 0], coords[:, 1]
        st.caption(f"K-Means k={model['k']} · silhouette={model['silhouette']:.2f} "
                   f"· projection PCA 2D")
        st.plotly_chart(px.scatter(d, x="PC1", y="PC2", color="cluster",
                                   hover_data=["name", "tss_computed", "np_computed"],
                                   opacity=0.6), use_container_width=True)

        st.subheader("Profil moyen par cluster")
        prof = d.groupby("cluster")[["tss_computed", "np_computed", "intensity_factor",
                                     "moving_time", "elevation_gain"]].mean().round(1)
        st.dataframe(prof, use_container_width=True)
