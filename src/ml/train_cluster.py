"""Clustering non supervisé des séances en profils d'entraînement.

K-Means (k choisi par silhouette) + DBSCAN (séances atypiques). Le cluster
assigné est réécrit dans MongoDB (stream_features.cluster_id) et le modèle
sérialisé dans models/.

Lancement : python -m src.ml.train_cluster
"""
from __future__ import annotations

import sys

import joblib
import numpy as np
import pandas as pd
from pymongo import MongoClient, UpdateOne
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import settings
from src.ml.data import load_ml_frame

FEATURES = [
    "intensity_factor", "variability_index", "tss_computed", "np_computed",
    "moving_time", "elevation_gain", "hr_mean", "efficiency_factor",
    "pct_z1", "pct_z2", "pct_z3", "pct_z4", "pct_z5",
]


def write_clusters_to_mongo(ids, labels) -> None:
    try:
        db = MongoClient(settings.MONGO_URI, serverSelectionTimeoutMS=2000)[settings.MONGO_DB]
        db.command("ping")
        ops = [UpdateOne({"activity_id": int(i)}, {"$set": {"cluster_id": int(c)}})
               for i, c in zip(ids, labels)]
        db.stream_features.bulk_write(ops, ordered=False)
        print(f"  cluster_id réécrit dans MongoDB pour {len(ops)} séances.")
    except Exception as e:
        print(f"  (MongoDB non mis à jour : {e})")


def main() -> None:
    for _s in (sys.stdout, sys.stderr):
        try:
            _s.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass

    df = load_ml_frame()
    feats = [c for c in FEATURES if c in df.columns]
    data = df.dropna(subset=feats).copy()
    X = data[feats].values
    print(f"Clustering sur {len(data)} séances, {len(feats)} features.")

    Xs = StandardScaler().fit_transform(X)

    # K-Means : choix de k par silhouette
    print("\n=== K-Means : sélection de k ===")
    best_k, best_sil = 4, -1.0
    for k in range(2, 9):
        km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(Xs)
        sil = silhouette_score(Xs, km.labels_)
        print(f"  k={k} : silhouette={sil:.3f}")
        if sil > best_sil:
            best_k, best_sil = k, sil

    kmeans = Pipeline([("scaler", StandardScaler()),
                       ("km", KMeans(n_clusters=best_k, n_init=10, random_state=42))])
    labels = kmeans.fit_predict(X)
    print(f"→ k retenu = {best_k} (silhouette {best_sil:.3f})")

    # DBSCAN : détection de séances atypiques
    db_labels = DBSCAN(eps=2.0, min_samples=10).fit_predict(Xs)
    n_noise = int((db_labels == -1).sum())
    n_clusters = len(set(db_labels)) - (1 if -1 in db_labels else 0)
    print(f"DBSCAN : {n_clusters} clusters, {n_noise} séances atypiques (bruit).")

    write_clusters_to_mongo(data["activity_id"].values, labels)

    models_dir = settings.ROOT / "models"
    models_dir.mkdir(exist_ok=True)
    joblib.dump({"pipeline": kmeans, "features": feats, "k": best_k,
                 "silhouette": best_sil}, models_dir / "cluster_model.pkl")
    print(f"\n✅ K-Means (k={best_k}) → models/cluster_model.pkl")


if __name__ == "__main__":
    main()
