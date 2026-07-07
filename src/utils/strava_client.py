"""Client HTTP pour l'API REST Strava.

Gère :
  - le rafraîchissement du token d'accès (le refresh_token Strava est stable,
    mais on persiste toujours celui renvoyé au cas où) ;
  - le rate-limiting : Strava autorise 200 req / 15 min et 2000 req / jour.
    On lit l'en-tête `X-RateLimit-Usage` pour dormir jusqu'à la prochaine
    fenêtre de 15 min quand on approche du quota, et on gère les 429 ;
  - la pagination des activités (pas de curseur : on itère par page).
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from typing import Iterator

import requests

from config import settings

API = "https://www.strava.com/api/v3"
OAUTH = "https://www.strava.com/oauth/token"

# Clés de streams telles que nommées par l'API REST (attention : "heartrate"
# en un mot, différent du MCP qui utilisait "heart_rate").
STREAM_KEYS = [
    "time", "heartrate", "watts", "cadence", "altitude",
    "velocity_smooth", "distance", "latlng", "grade_smooth", "temp", "moving",
]


class StravaClient:
    def __init__(self) -> None:
        if not (settings.STRAVA_CLIENT_ID and settings.STRAVA_CLIENT_SECRET
                and settings.STRAVA_REFRESH_TOKEN):
            raise RuntimeError(
                "Secrets Strava manquants. Remplis .env "
                "(STRAVA_CLIENT_ID / SECRET / REFRESH_TOKEN) — "
                "voir `python -m src.etl.get_token`."
            )
        self.session = requests.Session()
        self._access_token: str | None = None
        self._expires_at: float = 0.0
        self._refresh_token = settings.STRAVA_REFRESH_TOKEN
        self._load_cache()

    # ── Gestion des tokens ────────────────────────────────────────────────
    def _load_cache(self) -> None:
        if settings.TOKEN_CACHE.exists():
            data = json.loads(settings.TOKEN_CACHE.read_text())
            self._access_token = data.get("access_token")
            self._expires_at = data.get("expires_at", 0.0)
            self._refresh_token = data.get("refresh_token", self._refresh_token)

    def _save_cache(self) -> None:
        settings.TOKEN_CACHE.write_text(json.dumps({
            "access_token": self._access_token,
            "expires_at": self._expires_at,
            "refresh_token": self._refresh_token,
        }, indent=2))

    def _refresh(self) -> None:
        resp = requests.post(OAUTH, data={
            "client_id": settings.STRAVA_CLIENT_ID,
            "client_secret": settings.STRAVA_CLIENT_SECRET,
            "grant_type": "refresh_token",
            "refresh_token": self._refresh_token,
        }, timeout=30)
        resp.raise_for_status()
        tok = resp.json()
        self._access_token = tok["access_token"]
        self._expires_at = tok["expires_at"]           # epoch (secondes)
        self._refresh_token = tok["refresh_token"]     # persister systématiquement
        self._save_cache()

    def _auth_header(self) -> dict[str, str]:
        # 60 s de marge avant expiration.
        if not self._access_token or time.time() > self._expires_at - 60:
            self._refresh()
        return {"Authorization": f"Bearer {self._access_token}"}

    # ── Rate-limiting ─────────────────────────────────────────────────────
    @staticmethod
    def _sleep_to_next_window() -> None:
        """Dort jusqu'au prochain multiple de 15 min (+2 s de marge)."""
        now = datetime.now(timezone.utc)
        minutes_into = now.minute % 15
        wait = (15 - minutes_into) * 60 - now.second + 2
        print(f"  ⏳ quota 15 min atteint — pause {wait // 60} min {wait % 60} s…")
        time.sleep(max(wait, 5))

    def _respect_limits(self, resp: requests.Response) -> None:
        usage = resp.headers.get("X-RateLimit-Usage")   # ex: "180,900"
        limit = resp.headers.get("X-RateLimit-Limit")   # ex: "200,2000"
        if not usage or not limit:
            return
        short_used, daily_used = (int(x) for x in usage.split(","))
        short_max, daily_max = (int(x) for x in limit.split(","))
        if daily_used >= daily_max - 1:
            raise RuntimeError(
                f"Quota JOURNALIER Strava atteint ({daily_used}/{daily_max}). "
                "Relance le script demain — il reprendra où il s'est arrêté."
            )
        if short_used >= short_max - 2:
            self._sleep_to_next_window()

    # ── Requête générique avec backoff ────────────────────────────────────
    def get(self, path: str, params: dict | None = None, *, retries: int = 5):
        url = f"{API}{path}"
        for attempt in range(retries):
            resp = self.session.get(url, headers=self._auth_header(),
                                    params=params, timeout=60)
            if resp.status_code == 429:
                self._sleep_to_next_window()
                continue
            if resp.status_code in (500, 502, 503, 504):
                time.sleep(2 ** attempt)
                continue
            if resp.status_code == 404:
                return None  # activité/stream inexistant → à gérer par l'appelant
            if resp.status_code in (401, 403):
                raise RuntimeError(
                    f"{resp.status_code} refusé sur {path}. Réponse Strava :\n"
                    f"  {resp.text}\n"
                    "→ Scope insuffisant ? Supprime config/.strava_token_cache.json, "
                    "relance `python -m src.etl.get_token` en cochant TOUTES les cases "
                    "de permission, puis mets à jour STRAVA_REFRESH_TOKEN dans .env."
                )
            resp.raise_for_status()
            self._respect_limits(resp)
            return resp.json()
        raise RuntimeError(f"Échec après {retries} tentatives : GET {path}")

    # ── Endpoints ─────────────────────────────────────────────────────────
    def get_athlete(self) -> dict:
        return self.get("/athlete")

    def iter_activities(self, per_page: int = 200) -> Iterator[dict]:
        """Itère sur TOUTES les activités (résumés), page par page."""
        page = 1
        while True:
            batch = self.get("/athlete/activities",
                             {"per_page": per_page, "page": page})
            if not batch:
                return
            yield from batch
            if len(batch) < per_page:
                return
            page += 1

    def get_activity_detail(self, activity_id: int) -> dict | None:
        """Détail complet : description (NLP) + perceived_exertion (RPE)."""
        return self.get(f"/activities/{activity_id}",
                        {"include_all_efforts": "false"})

    def get_streams(self, activity_id: int) -> dict | None:
        return self.get(f"/activities/{activity_id}/streams", {
            "keys": ",".join(STREAM_KEYS),
            "key_by_type": "true",
        })
