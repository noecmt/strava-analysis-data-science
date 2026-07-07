"""Configuration centrale du projet (chargée depuis .env)."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# Racine du projet = deux niveaux au-dessus de ce fichier (config/settings.py)
ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

# ── Secrets Strava ────────────────────────────────────────────────────────
STRAVA_CLIENT_ID = os.getenv("STRAVA_CLIENT_ID", "")
STRAVA_CLIENT_SECRET = os.getenv("STRAVA_CLIENT_SECRET", "")
STRAVA_REFRESH_TOKEN = os.getenv("STRAVA_REFRESH_TOKEN", "")

# Le token d'accès (courte durée) est mis en cache ici entre deux exécutions.
TOKEN_CACHE = ROOT / "config" / ".strava_token_cache.json"

# ── Paramètres analyse ────────────────────────────────────────────────────
FTP = int(os.getenv("FTP", "250"))

# ── MongoDB ───────────────────────────────────────────────────────────────
MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017")
MONGO_DB = os.getenv("MONGO_DB", "strava_analytics")

# ── Arborescence des données ──────────────────────────────────────────────
DATA_RAW = ROOT / "data" / "raw"
ACTIVITIES_FILE = DATA_RAW / "activities.json"   # toutes les sorties (résumés)
ATHLETE_FILE = DATA_RAW / "athlete.json"
STREAMS_DIR = DATA_RAW / "streams"               # un fichier {id}.json par sortie
DETAILS_DIR = DATA_RAW / "details"               # détail complet (description, RPE…)

for _d in (DATA_RAW, STREAMS_DIR, DETAILS_DIR):
    _d.mkdir(parents=True, exist_ok=True)
