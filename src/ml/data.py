"""Accès aux données ML depuis MongoDB (avec repli sur les Parquet locaux).

`load_ml_frame()` renvoie une table jointe workouts + stream_features
(clé activity_id) prête pour la modélisation.
"""
from __future__ import annotations

import pandas as pd
from pymongo import MongoClient

from config import settings

PROCESSED = settings.ROOT / "data" / "processed"


def _from_mongo() -> tuple[pd.DataFrame, pd.DataFrame] | None:
    try:
        db = MongoClient(settings.MONGO_URI, serverSelectionTimeoutMS=2000)[settings.MONGO_DB]
        db.command("ping")
        w = pd.DataFrame(list(db.workouts.find({}, {"_id": 0})))
        f = pd.DataFrame(list(db.stream_features.find({}, {"_id": 0})))
        if w.empty or f.empty:
            return None
        return w, f
    except Exception:
        return None


def _from_parquet() -> tuple[pd.DataFrame, pd.DataFrame]:
    w = pd.read_parquet(PROCESSED / "workouts.parquet")
    f = pd.read_parquet(PROCESSED / "stream_features.parquet")
    return w, f


def load_workouts() -> pd.DataFrame:
    src = _from_mongo() or _from_parquet()
    return src[0]


def load_ml_frame() -> pd.DataFrame:
    """Table jointe workouts + stream_features (1 ligne / séance)."""
    w, f = _from_mongo() or _from_parquet()
    # Colonnes en double (sport_type, start_date) → on garde celles de workouts.
    dup = [c for c in f.columns if c in w.columns and c != "activity_id"]
    df = w.merge(f.drop(columns=dup), on="activity_id", how="inner")
    return df
