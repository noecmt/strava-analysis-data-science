"""Chargement des données transformées dans MongoDB.

Lit les Parquet produits par transform_spark.py et fait un upsert idempotent
(clé = activity_id) dans les collections `workouts` et `stream_features`.
Les streams bruts restent en JSON local (lus à la demande par l'app) — trop
volumineux pour être dupliqués en base sans intérêt pour le ML.

Lancement : python -m src.etl.load
"""
from __future__ import annotations

import sys

import pandas as pd
from pymongo import ASCENDING, MongoClient, UpdateOne

from config import settings

PROCESSED = settings.ROOT / "data" / "processed"


def _upsert(coll, df: pd.DataFrame, key: str = "activity_id") -> int:
    # NaN pandas → None (BSON propre) ; on ignore les lignes sans clé.
    records = df.where(pd.notnull(df), None).to_dict("records")
    ops = [UpdateOne({key: r[key]}, {"$set": r}, upsert=True)
           for r in records if r.get(key) is not None]
    if not ops:
        return 0
    res = coll.bulk_write(ops, ordered=False)
    return res.upserted_count + res.modified_count


def main() -> None:
    for _s in (sys.stdout, sys.stderr):
        try:
            _s.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass

    client = MongoClient(settings.MONGO_URI)
    db = client[settings.MONGO_DB]

    print(f"→ MongoDB : {settings.MONGO_URI} / base {settings.MONGO_DB}")

    workouts = pd.read_parquet(PROCESSED / "workouts.parquet")
    features = pd.read_parquet(PROCESSED / "stream_features.parquet")

    n_w = _upsert(db.workouts, workouts)
    print(f"  workouts : {n_w} documents upsertés")
    n_f = _upsert(db.stream_features, features)
    print(f"  stream_features : {n_f} documents upsertés")

    # Index
    db.workouts.create_index([("activity_id", ASCENDING)], unique=True)
    db.workouts.create_index([("sport_type", ASCENDING)])
    db.workouts.create_index([("relative_effort", ASCENDING)])
    db.stream_features.create_index([("activity_id", ASCENDING)], unique=True)
    db.stream_features.create_index([("cluster_id", ASCENDING)])

    print("✅ Chargement MongoDB terminé.")
    client.close()


if __name__ == "__main__":
    main()
