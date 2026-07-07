# Strava Sports Analytics

Projet Data Science M1 (Ynov) — analyse de données d'entraînement d'endurance issues de l'**API Strava**,
pour prédire l'effort perçu, détecter des profils de séances et repérer la fatigue intra-séance à partir
de séries temporelles physiologiques massives (puissance, fréquence cardiaque, cadence — 1 point/seconde).

> Le projet utilisait initialement l'API Nolio (abonnement payant). Il a été basculé sur **Strava**
> (gratuite, données personnelles déjà riches) le 6 juillet.

## Problématique

À partir de ~1990 séances (dont 1897 sorties vélo) enregistrées seconde par seconde (**~10M+ points**) :

1. **Régression** — prédire un proxy d'effort perçu (`relative_effort` Strava) depuis les métriques objectives.
2. **Clustering** — regrouper automatiquement les séances par type (récup / endurance / intensif…).
3. **Détection de fatigue** — dérive cardiaque et découplage puissance/FC intra-séance.
4. **NLP** — traitement des descriptions textuelles *(axe fragile : descriptions quasi vides, voir Limites)*.

## Architecture

```
Strava API → extract_strava.py → JSON bruts (data/raw/) → transform_spark.py → MongoDB → ML / Streamlit
```

| Étape | Fichier | Rôle |
|-------|---------|------|
| Extraction | `src/etl/extract_strava.py` + `src/utils/strava_client.py` | OAuth 2.0, pull résumés + streams, reprenable |
| Transform | `src/etl/transform_spark.py` *(à venir)* | PySpark : explosion des streams + feature engineering |
| Load | `src/etl/load.py` *(à venir)* | Upsert MongoDB (idempotent) |
| ML | `src/ml/` *(à venir)* | régression / clustering / NLP → `models/*.pkl` |
| App | `app/streamlit_app.py` *(à venir)* | dashboard 4 pages |

## Installation

```bash
make install          # ou : pip install -r requirements.txt
cp .env.example .env  # puis remplir les secrets (voir ci-dessous)
```

## Configuration Strava (une seule fois)

1. Crée une application sur <https://www.strava.com/settings/api>
   avec **Authorization Callback Domain = `localhost`**.
2. Reporte `Client ID` et `Client Secret` dans `.env` (`STRAVA_CLIENT_ID`, `STRAVA_CLIENT_SECRET`).
3. Lance l'autorisation :

   ```bash
   make token          # ou : python -m src.etl.get_token
   ```

   Une page Strava s'ouvre — **coche TOUTES les cases** (dont *View data about your activities*),
   sinon les activités renverront une erreur 401.
4. Colle le `STRAVA_REFRESH_TOKEN` affiché dans `.env`.
5. Renseigne aussi ton `FTP` (puissance seuil, en watts) dans `.env`.

## Extraction des données

```bash
python -m src.etl.extract_strava --limit 20   # test rapide (~1 min)
python -m src.etl.extract_strava              # tout (streams-only)
```

Sortie :

```
data/raw/
├── athlete.json          # profil
├── activities.json       # tous les résumés (contient relative_effort = cible ML)
└── streams/{id}.json     # séries seconde/seconde : watts, heartrate, cadence, altitude…
```

**Reprenable** : le script saute les fichiers déjà téléchargés. Les *rate limits* Strava
(200 req/15 min, 2000 req/jour) sont gérés automatiquement ; un pull complet des ~1990 séances
dépasse le quota journalier → relancer le lendemain pour terminer (pas nécessaire : quelques
centaines de séances suffisent largement).

## Points d'attention

- **Cible de régression = `relative_effort`** (Suffer Score), pas `perceived_exertion` (jamais renseigné).
- **NLP limité** : `description` remplie à ~1%, `name` auto-généré → axe #4 à repenser ou réduire.
- **Secrets** : `.env` et `config/.strava_token_cache.json` ne doivent jamais être commités (`.gitignore`).
- **Windows** : les scripts forcent l'UTF-8 en sortie (console cp1252 sinon en erreur sur les emojis).

## Stack

Python 3 · `requests` · PySpark 3.5 · MongoDB (`pymongo`) · scikit-learn / xgboost · nltk / spacy ·
Streamlit · matplotlib / seaborn / plotly.

Voir `CLAUDE.md` pour les détails d'implémentation, `DATA_SCHEMAS.md` pour les schémas de données,
`PROJECT_BRIEF.md` pour le cadrage du sujet.
