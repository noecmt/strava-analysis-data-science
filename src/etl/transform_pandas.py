"""Feature engineering en pandas/numpy (alternative à transform_spark.py).

Même sortie que transform_spark.py (mêmes colonnes), mais exécution locale
fiable : on traite les ~1990 fichiers streams un par un (chacun ~0,5 Mo).
Rapide et sans l'overhead Spark, qui se bloque sur ce setup Windows avec
autant de petits fichiers. transform_spark.py reste la version « big data »
de démonstration (validée sur échantillon).

Sorties (data/processed/) : workouts.parquet, stream_features.parquet.
Lancement : python -m src.etl.transform_pandas
"""
from __future__ import annotations

import json
import sys
import warnings

import numpy as np
import pandas as pd
from tqdm import tqdm

from config import settings

warnings.filterwarnings("ignore", category=RuntimeWarning)  # nanmean d'array vide

ZONE_BOUNDS = [0.55, 0.75, 0.90, 1.05]


def _arr(streams: dict, key: str) -> np.ndarray:
    """Extrait le tableau .data d'un type de stream → np.array float (None→nan)."""
    node = streams.get(key) or {}
    data = node.get("data")
    if not data:
        return np.array([], dtype=float)
    return np.array(data, dtype=float)


def _safe(fn, a: np.ndarray):
    return float(fn(a)) if a.size and not np.all(np.isnan(a)) else np.nan


def features_one(activity_id: int, streams: dict, ftp: float) -> dict | None:
    watts = _arr(streams, "watts")
    hr = _arr(streams, "heartrate")
    cad = _arr(streams, "cadence")
    n = max(watts.size, hr.size, cad.size)
    if n == 0:
        return None  # séance sans capteur

    z1, z2, z3, z4 = (b * ftp for b in ZONE_BOUNDS)
    w_valid = watts[~np.isnan(watts)] if watts.size else np.array([])
    denom = w_valid.size

    def pct(mask_count):
        return mask_count / denom if denom else np.nan

    np_computed = float(np.nanmean(watts ** 4) ** 0.25) if w_valid.size else np.nan
    watts_mean = _safe(np.nanmean, watts)

    # Découpage en deux moitiés (dérive / découplage)
    mid = n // 2
    hr1, hr2 = hr[:mid], hr[mid:]
    w1, w2 = watts[:mid], watts[mid:]
    hr1m, hr2m = _safe(np.nanmean, hr1), _safe(np.nanmean, hr2)
    w1m, w2m = _safe(np.nanmean, w1), _safe(np.nanmean, w2)

    row = {
        "activity_id": activity_id,
        "n_points": n,
        "watts_mean": watts_mean,
        "watts_std": _safe(np.nanstd, watts),
        "watts_p95": _safe(lambda a: np.nanpercentile(a, 95), watts),
        "np_computed": np_computed,
        "hr_mean": _safe(np.nanmean, hr),
        "hr_max": _safe(np.nanmax, hr),
        "hr_std": _safe(np.nanstd, hr),
        "hr_p95": _safe(lambda a: np.nanpercentile(a, 95), hr),
        "cadence_mean": _safe(np.nanmean, cad),
        "pct_z1": pct(np.sum(w_valid < z1)),
        "pct_z2": pct(np.sum((w_valid >= z1) & (w_valid < z2))),
        "pct_z3": pct(np.sum((w_valid >= z2) & (w_valid < z3))),
        "pct_z4": pct(np.sum((w_valid >= z3) & (w_valid < z4))),
        "pct_z5": pct(np.sum(w_valid >= z4)),
    }
    # Features dérivées
    row["variability_index"] = np_computed / watts_mean if watts_mean else np.nan
    row["intensity_factor"] = np_computed / ftp if not np.isnan(np_computed) else np.nan
    row["tss_computed"] = (
        (n * np_computed * row["intensity_factor"]) / (ftp * 3600.0) * 100.0
        if not np.isnan(np_computed) else np.nan)
    row["efficiency_factor"] = np_computed / row["hr_mean"] if row["hr_mean"] else np.nan
    row["cardiac_drift"] = hr2m - hr1m
    row["decoupling_ratio"] = (
        ((w1m / hr1m) - (w2m / hr2m)) / (w1m / hr1m) * 100.0
        if hr1m and hr2m and w1m else np.nan)
    return row


def build_workouts() -> pd.DataFrame:
    acts = json.loads(settings.ACTIVITIES_FILE.read_text(encoding="utf-8"))
    rows = []
    for a in acts:
        rows.append({
            "activity_id": a.get("id"),
            "name": a.get("name"),
            "sport_type": a.get("sport_type"),
            "start_date": a.get("start_date_local"),
            "distance": a.get("distance"),
            "moving_time": a.get("moving_time"),
            "elapsed_time": a.get("elapsed_time"),
            "elevation_gain": a.get("total_elevation_gain"),
            "avg_speed": a.get("average_speed"),
            "max_speed": a.get("max_speed"),
            "avg_cadence": a.get("average_cadence"),
            "avg_watts": a.get("average_watts"),
            "np_strava": a.get("weighted_average_watts"),
            "max_watts": a.get("max_watts"),
            "avg_hr": a.get("average_heartrate"),
            "max_hr": a.get("max_heartrate"),
            "kilojoules": a.get("kilojoules"),
            "has_hr": a.get("has_heartrate"),
            "has_power": a.get("device_watts"),
            "is_manual": a.get("manual"),
            "relative_effort": a.get("suffer_score"),
        })
    return pd.DataFrame(rows)


def main() -> None:
    for _s in (sys.stdout, sys.stderr):
        try:
            _s.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass

    out = settings.ROOT / "data" / "processed"
    out.mkdir(parents=True, exist_ok=True)
    ftp = float(settings.FTP)

    print("→ Métadonnées (workouts)…")
    workouts = build_workouts()
    workouts.to_parquet(out / "workouts.parquet", index=False)
    print(f"  {len(workouts)} séances.")

    print(f"→ Feature engineering des streams (FTP={ftp:.0f})…")
    files = sorted(settings.STREAMS_DIR.glob("*.json"))
    rows = []
    for fp in tqdm(files, desc="Streams"):
        aid = int(fp.stem)
        try:
            streams = json.loads(fp.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        r = features_one(aid, streams, ftp)
        if r is not None:
            rows.append(r)

    features = pd.DataFrame(rows)
    features.to_parquet(out / "stream_features.parquet", index=False)
    print(f"  features calculées pour {len(features)} séances.")
    print("✅ Transform (pandas) terminé → data/processed/*.parquet")


if __name__ == "__main__":
    main()
