"""Autorisation Strava — à lancer UNE SEULE FOIS.

Pré-requis : avoir créé une app sur https://www.strava.com/settings/api
avec "Authorization Callback Domain" = localhost, puis rempli
STRAVA_CLIENT_ID et STRAVA_CLIENT_SECRET dans .env.

Le script ouvre un mini-serveur local, t'envoie sur la page d'autorisation
Strava, récupère le code au retour, l'échange contre un refresh_token et
l'affiche pour que tu le colles dans .env (STRAVA_REFRESH_TOKEN).
"""
from __future__ import annotations

import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlparse

import requests

from config import settings

PORT = 8721
REDIRECT_URI = f"http://localhost:{PORT}/exchange_token"
SCOPE = "read,activity:read_all,profile:read_all"

_code: str | None = None


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        global _code
        qs = parse_qs(urlparse(self.path).query)
        _code = qs.get("code", [None])[0]
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        msg = "✅ Autorisation reçue, tu peux fermer cet onglet." if _code \
            else "❌ Aucun code reçu."
        self.wfile.write(f"<h2>{msg}</h2>".encode())

    def log_message(self, *args):  # silence les logs HTTP
        pass


def main() -> None:
    if not (settings.STRAVA_CLIENT_ID and settings.STRAVA_CLIENT_SECRET):
        raise SystemExit("Remplis d'abord STRAVA_CLIENT_ID / SECRET dans .env")

    auth_url = (
        "https://www.strava.com/oauth/authorize"
        f"?client_id={settings.STRAVA_CLIENT_ID}"
        f"&redirect_uri={REDIRECT_URI}"
        "&response_type=code&approval_prompt=force"
        f"&scope={SCOPE}"
    )
    print("→ Ouverture du navigateur pour autoriser l'accès…")
    print(f"  (si rien ne s'ouvre, colle cette URL) :\n  {auth_url}\n")
    webbrowser.open(auth_url)

    server = HTTPServer(("localhost", PORT), _Handler)
    server.handle_request()  # attend le retour (une seule requête)

    if not _code:
        raise SystemExit("Pas de code d'autorisation reçu.")

    resp = requests.post("https://www.strava.com/oauth/token", data={
        "client_id": settings.STRAVA_CLIENT_ID,
        "client_secret": settings.STRAVA_CLIENT_SECRET,
        "code": _code,
        "grant_type": "authorization_code",
    }, timeout=30)
    resp.raise_for_status()
    tok = resp.json()

    # Le cache contient l'ancien token (scope potentiellement obsolète) et
    # aurait priorité sur .env — on le supprime pour repartir propre.
    settings.TOKEN_CACHE.unlink(missing_ok=True)

    print("\n" + "=" * 60)
    print("✅ Copie cette ligne dans ton fichier .env :\n")
    print(f"STRAVA_REFRESH_TOKEN={tok['refresh_token']}")
    print("=" * 60)


if __name__ == "__main__":
    main()
