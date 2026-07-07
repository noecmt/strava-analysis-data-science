"""Chronométrage des temps de traitement / réponse pour la slide « Rapidité ».

Mesure, avec les vraies données du projet :
  - chargement des données (Parquet, et MongoDB si le service est lancé) ;
  - entraînement des 3 modèles de régression (LinearReg / RandomForest / XGBoost) ;
  - latence d'inférence (prédiction sur 1 séance), moyennée ;
  - une requête MongoDB indexée sur activity_id (si MongoDB dispo).

Lancement : python slides/measure_perf.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

# Rendre les imports du projet disponibles quand on lance le script directement.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from src.ml.data import PROCESSED, load_ml_frame
from src.ml.train_rpe import FEATURES, TARGET

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass


def _timed(label, fn):
    t0 = time.perf_counter()
    out = fn()
    dt = time.perf_counter() - t0
    print(f"  {label:<42} {dt*1000:8.1f} ms")
    return out, dt


def main() -> None:
    print("=== Chargement des données ===")

    import pandas as pd
    _timed("Lecture Parquet (workouts + stream_features)",
           lambda: (pd.read_parquet(PROCESSED / "workouts.parquet"),
                    pd.read_parquet(PROCESSED / "stream_features.parquet")))

    df, _ = _timed("Jointure ML complète (load_ml_frame)", load_ml_frame)
    feats = [c for c in FEATURES if c in df.columns]
    df = df.dropna(subset=[TARGET])
    X, y = df[feats], df[TARGET].astype(float)
    print(f"  -> {len(df)} séances, {len(feats)} features")

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)

    models = {
        "LinearRegression": LinearRegression(),
        "RandomForest": RandomForestRegressor(n_estimators=300, n_jobs=-1, random_state=42),
        "XGBoost": XGBRegressor(n_estimators=400, learning_rate=0.05, max_depth=5,
                                subsample=0.8, colsample_bytree=0.8, random_state=42),
    }

    print("\n=== Entraînement (temps d'apprentissage) ===")
    fitted = {}
    for name, model in models.items():
        pipe = Pipeline([("imp", SimpleImputer(strategy="median")), ("model", model)])
        (_, _), _ = _timed(f"fit {name}", lambda p=pipe: (p.fit(X_tr, y_tr), None))
        fitted[name] = pipe

    print("\n=== Inférence (latence d'une prédiction) ===")
    one = X_te.iloc[[0]]
    for name, pipe in fitted.items():
        n = 200
        t0 = time.perf_counter()
        for _ in range(n):
            pipe.predict(one)
        dt = (time.perf_counter() - t0) / n
        print(f"  predict 1 séance — {name:<20} {dt*1000:8.3f} ms  (moy. sur {n})")

    # Batch : prédire tout le jeu de test d'un coup.
    n = 50
    t0 = time.perf_counter()
    for _ in range(n):
        fitted["XGBoost"].predict(X_te)
    dt = (time.perf_counter() - t0) / n
    print(f"  predict {len(X_te)} séances (batch) — XGBoost   {dt*1000:8.3f} ms  (moy. sur {n})")

    print("\n=== MongoDB (si lancé) ===")
    try:
        from pymongo import MongoClient
        from config import settings
        db = MongoClient(settings.MONGO_URI, serverSelectionTimeoutMS=1500)[settings.MONGO_DB]
        db.command("ping")
        aid = int(df["activity_id"].iloc[0])
        _timed("find_one indexé sur activity_id",
               lambda: db.workouts.find_one({"activity_id": aid}))
        _timed("count workouts", lambda: db.workouts.count_documents({}))
    except Exception as e:  # pragma: no cover - dépend de l'environnement
        print(f"  MongoDB non disponible ({type(e).__name__}) — mesure ignorée.")

    print("\nTerminé.")


if __name__ == "__main__":
    main()
