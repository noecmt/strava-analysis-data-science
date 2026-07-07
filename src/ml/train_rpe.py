"""Régression : prédire l'effort perçu (proxy = relative_effort de Strava)
à partir des métriques objectives de séance.

Compare Régression linéaire / Random Forest / XGBoost, puis sérialise le
meilleur modèle dans models/.

Lancement : python -m src.ml.train_rpe
"""
from __future__ import annotations

import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from config import settings
from src.ml.data import load_ml_frame

TARGET = "relative_effort"
FEATURES = [
    "distance", "moving_time", "elevation_gain", "avg_speed", "max_speed",
    "np_computed", "watts_mean", "watts_std", "watts_p95", "variability_index",
    "intensity_factor", "tss_computed", "efficiency_factor",
    "cardiac_drift", "decoupling_ratio",
    "hr_mean", "hr_max", "hr_std", "cadence_mean", "kilojoules",
    "pct_z1", "pct_z2", "pct_z3", "pct_z4", "pct_z5",
]

MODELS = {
    "LinearRegression": LinearRegression(),
    "RandomForest": RandomForestRegressor(n_estimators=300, n_jobs=-1, random_state=42),
    "XGBoost": XGBRegressor(n_estimators=400, learning_rate=0.05, max_depth=5,
                            subsample=0.8, colsample_bytree=0.8, random_state=42),
}


def main() -> None:
    for _s in (sys.stdout, sys.stderr):
        try:
            _s.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass

    df = load_ml_frame()
    feats = [c for c in FEATURES if c in df.columns]
    df = df.dropna(subset=[TARGET])
    X, y = df[feats], df[TARGET].astype(float)
    print(f"Dataset : {len(df)} séances, {len(feats)} features, cible={TARGET}")

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)

    results, fitted = [], {}
    for name, model in MODELS.items():
        pipe = Pipeline([("imp", SimpleImputer(strategy="median")), ("model", model)])
        pipe.fit(X_tr, y_tr)
        pred = pipe.predict(X_te)
        rmse = np.sqrt(mean_squared_error(y_te, pred))
        results.append({"modèle": name, "RMSE": rmse,
                        "MAE": mean_absolute_error(y_te, pred),
                        "R2": r2_score(y_te, pred)})
        fitted[name] = pipe

    res = pd.DataFrame(results).sort_values("RMSE").reset_index(drop=True)
    print("\n=== Comparaison des modèles (test) ===")
    print(res.round(3).to_string(index=False))

    best = res.iloc[0]["modèle"]
    models_dir = settings.ROOT / "models"
    models_dir.mkdir(exist_ok=True)
    joblib.dump({"pipeline": fitted[best], "features": feats, "target": TARGET,
                 "metrics": res.to_dict("records")},
                models_dir / "rpe_model.pkl")
    print(f"\n✅ Meilleur modèle : {best} → models/rpe_model.pkl")


if __name__ == "__main__":
    main()
