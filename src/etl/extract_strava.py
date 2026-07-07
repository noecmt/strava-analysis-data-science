"""Extraction Strava → JSON local (data/raw/).

Pipeline :
  1. profil athlète            → data/raw/athlete.json
  2. tous les résumés d'activité → data/raw/activities.json
  3. pour chaque activité :
       - détail  (description NLP + perceived_exertion/RPE) → data/raw/details/{id}.json
       - streams (séries seconde par seconde)              → data/raw/streams/{id}.json

Idempotent & reprenable : un fichier déjà présent n'est pas retéléchargé.
Relance simplement le script après un quota atteint.

Usage :
    python -m src.etl.extract_strava                # tout
    python -m src.etl.extract_strava --no-detail    # sans le détail (2x plus rapide)
    python -m src.etl.extract_strava --limit 20     # test rapide sur 20 sorties
"""
from __future__ import annotations

import argparse
import json
import sys

from tqdm import tqdm

# Windows : forcer une sortie UTF-8 (la console cp1252 plante sur →, emojis…).
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

from config import settings
from src.utils.strava_client import StravaClient


def _dump(path, obj) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-detail", action="store_true",
                    help="télécharger aussi le détail (description/RPE) — "
                         "inutile ici : 0%% de perceived_exertion, ~1%% de description, "
                         "et ça double la conso de quota. Désactivé par défaut.")
    ap.add_argument("--limit", type=int, default=None,
                    help="limiter au N sorties les plus récentes (test)")
    args = ap.parse_args()

    client = StravaClient()

    # 1) Profil
    print("→ Profil athlète…")
    _dump(settings.ATHLETE_FILE, client.get_athlete())

    # 2) Liste complète des sorties (peu de requêtes, on rafraîchit à chaque run)
    print("→ Liste des activités…")
    activities = list(client.iter_activities())
    if args.limit:
        activities = activities[:args.limit]
    _dump(settings.ACTIVITIES_FILE, activities)
    print(f"  {len(activities)} activités trouvées.")

    # 3) Détail + streams par activité (le gros du volume → reprenable)
    skipped = downloaded = no_stream = 0
    for act in tqdm(activities, desc="Détails + streams"):
        aid = act["id"]

        if args.with_detail:
            dpath = settings.DETAILS_DIR / f"{aid}.json"
            if not dpath.exists():
                detail = client.get_activity_detail(aid)
                if detail is not None:
                    _dump(dpath, detail)

        spath = settings.STREAMS_DIR / f"{aid}.json"
        if spath.exists():
            skipped += 1
            continue
        streams = client.get_streams(aid)
        if not streams:                     # sortie sans capteur (saisie manuelle)
            _dump(spath, {})                # marqueur : traité, pas de données
            no_stream += 1
            continue
        _dump(spath, streams)
        downloaded += 1

    print(f"\n✅ Terminé — {downloaded} streams téléchargés, "
          f"{skipped} déjà présents, {no_stream} sans capteur.")


if __name__ == "__main__":
    main()
