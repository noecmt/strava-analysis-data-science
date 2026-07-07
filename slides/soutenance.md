---
marp: true
paginate: true
theme: default
size: 16:9
---

<style>
:root {
  --strava: #FC4C02;
  --ink: #1b1b1b;
  --muted: #6b7280;
  --line: #e5e7eb;
}
section {
  font-family: -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  color: var(--ink);
  font-size: 26px;
  padding: 48px 60px;
}
h1 { color: var(--strava); font-size: 46px; line-height: 1.1; }
h2 {
  color: var(--strava);
  font-size: 34px;
  border-bottom: 3px solid var(--strava);
  padding-bottom: 8px;
  margin-bottom: 18px;
}
h2 small { color: var(--muted); font-weight: 600; font-size: 18px; }
strong { color: var(--strava); }
em { color: var(--muted); font-style: normal; }
table { font-size: 22px; border-collapse: collapse; }
th { background: #fff3ee; color: var(--ink); }
td, th { border: 1px solid var(--line); padding: 6px 12px; }
tr.best td { background: #fff3ee; font-weight: 700; }
ul { line-height: 1.35; }
code { background: #f4f4f5; padding: 1px 6px; border-radius: 4px; font-size: 0.85em; }
.pipe { display: flex; align-items: stretch; gap: 0; flex-wrap: wrap; font-size: 18px; margin: 10px 0; }
.box {
  border: 2px solid var(--strava); border-radius: 8px;
  padding: 10px 12px; background: #fff8f5; text-align: center;
  display: flex; flex-direction: column; justify-content: center; min-width: 92px;
}
.box b { font-size: 16px; }
.box span { color: var(--muted); font-size: 13px; }
.arrow { display: flex; align-items: center; padding: 0 8px; color: var(--strava); font-weight: 700; font-size: 22px; }
.footnote { color: var(--muted); font-size: 17px; margin-top: 12px; }
.kpi { display: flex; gap: 26px; margin: 14px 0; }
.kpi div { text-align: center; }
.kpi b { display: block; color: var(--strava); font-size: 40px; line-height: 1; }
.kpi span { color: var(--muted); font-size: 16px; }
.cols { display: flex; gap: 34px; }
.cols > div { flex: 1; }
section.title { justify-content: center; }
section.title h1 { border: none; }
</style>

<!-- _class: title -->

# Strava Sports Analytics
### Analyse de mes données d'entraînement — de la collecte au modèle prédictif

**Noé Cramette** · Master 1 Data Science - Ynov
Soutenance du 7 juillet 2026

---

## Pourquoi mes données sportives ?

- Je suis **cycliste** : je connais le terrain, donc **je peux juger** si un résultat de modèle est crédible ou absurde.
- J'ai **8 ans** de données Strava déjà enregistrées : un dataset personnel, dense et gratuit.
- Départ sur l'API **Nolio** (planification d'entraînement) -> **payante**. Bascule vers **Strava** : API gratuite et compte déjà très riche.

**3 questions métier**, utiles pour piloter sa charge d'entraînement :

1. **Prédire l'effort** d'une séance à partir de ses métriques objectives *(régression)*
2. **Typer** automatiquement les séances : récup / endurance / intensif *(clustering)*
3. **Détecter la fatigue** intra-séance : dérive cardiaque, découplage puissance–FC

---

## Les données : le « big data » est dans les streams

<div class="kpi">
  <div><b>1990</b><span>séances (1897 vélo)</span></div>
  <div><b>~10,2 M</b><span>points seconde-par-seconde</span></div>
  <div><b>3 637 h</b><span>de sport cumulées</span></div>
  <div><b>2017–2026</b><span>~8 ans d'historique</span></div>
</div>

Deux niveaux de données via l'API Strava :

- **Résumé de séance** (`activities.json`) 1990 lignes : distance, durée, FC, dénivelé…
- **Streams** (`streams/{id}.json`) capteurs enregistrés **1 point / seconde** (watts, FC, altitude, cadence…).

> **Le big data n'est pas dans les 1990 lignes séance, mais dans les streams** : explosés à la seconde, c'est **~10 millions de lignes** de série temporelle, c'est là que le traitement distribué se justifie.

---

##  Architecture <small>· pipeline de bout en bout</small>

<div class="pipe">
  <div class="box"><b>Strava API</b><span>OAuth 2.0</span></div>
  <div class="arrow">&rarr;</div>
  <div class="box"><b>Extract</b><span>JSON brut</span></div>
  <div class="arrow">&rarr;</div>
  <div class="box"><b>Transform</b><span>features &rarr; Parquet</span></div>
  <div class="arrow">&rarr;</div>
  <div class="box"><b>Load</b><span>MongoDB</span></div>
  <div class="arrow">&rarr;</div>
  <div class="box"><b>ML</b><span>models/*.pkl</span></div>
  <div class="arrow">&rarr;</div>
  <div class="box"><b>Streamlit</b><span>dashboard</span></div>
</div>

- **Orchestré par un `Makefile`** : `make etl` → `make train` → `make app`.
- **Idempotent / reproductible** : extraction reprenable + écritures MongoDB en **upsert** (clé `activity_id`) -> on relance sans doublon.
- **Stack** : Python · pandas / PySpark · MongoDB · scikit-learn / XGBoost · Streamlit.

<div class="footnote">Chaque étape est un module découplé, on peut rejouer une étape sans refaire les autres.</div>

---

## SQL vs NoSQL → **MongoDB**

<div class="cols">
<div>

**Pourquoi NoSQL ici :**

- **JSON natif** depuis l'API → aucune conversion.
- **Schéma flexible** : tous les capteurs ne sont pas présents → **pas de colonnes NULL** à gérer.
- Les streams sont des **tableaux** de milliers d'éléments → type document naturel.

</div>
<div>

**Ce qu'imposerait le relationnel :**

- Une table `points` à **~10 M lignes** pour les streams → lourde à requêter par séance.

**Optimisation :**

- Index sur `activity_id` (unique), `sport_type`.
- Collections `workouts` + `stream_features`, clé de jointure `activity_id`.

</div>
</div>

<div class="footnote">Requête indexée mesurée : <b>find_one sur activity_id ≈ 3,5 ms</b> (voir slide Rapidité).</div>

---

## Pipeline ETL

<div class="pipe">
  <div class="box"><b>Extract</b><span>OAuth 2.0 · rate-limit<br>200/15min &amp; 2000/j<br></span></div>
  <div class="arrow">&rarr;</div>
  <div class="box"><b>Transform</b><span>feature engineering<br>physiologique</span></div>
  <div class="arrow">&rarr;</div>
  <div class="box"><b>Load</b><span>upsert MongoDB<br>(idempotent)</span></div>
</div>

- **Nettoyage / valeurs manquantes** : capteur absent = valeur manquante (pas une erreur) → chargé quand même.
- **Features métier** (pas que des moyennes) : puissance normalisée (NP), IF, TSS, index de variabilité, **dérive cardiaque**, **découplage puissance–FC**, distribution des zones Z1–Z5. *(FTP = à définir)*

> **Choix assumé** : la version PySpark (`posexplode` des streams → 10 M lignes) **freeze sous Windows** sur ~1990 petits fichiers (overhead JVM). Chemin de production = **pandas/numpy, ~1–2 min**, mêmes colonnes de sortie.».

---

## Analyse exploratoire (EDA) — faits saillants

<div class="cols">
<div>

- **Cible choisie par l'audit, pas par envie** :
  `perceived_exertion` (RPE manuel) rempli à **0 %** → on prédit `relative_effort` (Suffer Score Strava, basé FC), présent sur **~75 %** des séances.
- **Corrélations** cohérentes : durée et FC moyenne tirent l'effort vers le haut.

</div>
<div>

- **Détection d'anomalies** : DBSCAN isole **4,5 %** de séances atypiques.
- **Fatigue intra-séance** : la FC **dérive** en fin de sortie à puissance constante → mesurable seconde par seconde.

</div>
</div>

<div class="footnote">Visuels détaillés (distributions, matrice de corrélation, profil intra-séance) dans le notebook <code>01_eda.ipynb</code>.</div>

---

## Machine Learning & performances

**Régression** prédire `relative_effort` · 1498 séances · 25 features objectives

| Modèle | RMSE | MAE | R² |
|---|---|---|---|
| Régression linéaire *(baseline)* | 38,9 | 27,9 | 0,822 |
| Random Forest | 25,3 | 15,3 | 0,925 |
| **XGBoost** *(retenu)* | **21,9** | **12,8** | **0,943** |

- Features dominantes : **durée** + **FC moyenne** cohérent avec la définition FC du Suffer Score.
- **Clustering** K-Means : **k = 4** retenu *(récup / endurance / tempo / intensif)*. k = 2 est meilleur en silhouette mais ne sépare que « facile vs dur » → k = 4 pour l'**interprétabilité**.
- **NLP réduit** *(honnêteté)* : descriptions ~1 % vides → TF-IDF sur le `name` → sépare surtout matin/après-midi/soir. Axe **assumé**.

---

## Rapidité de traitement & temps de réponse

*Mesuré sur le laptop, données réelles (1498 séances) :*

| Étape | Temps mesuré |
|---|---|
| Transform ETL — ~10 M points (pandas) | **~1–2 min** |
| Chargement données (Parquet → jointure ML) | **~0,6 s** |
| Requête MongoDB indexée (`find_one` sur `activity_id`) | **~3,5 ms** |
| Entraînement — XGBoost / RandomForest | **0,56 s / 1,6 s** |
| **Inférence — 1 prédiction (XGBoost)** | **~1,6 ms** |
| Inférence — 300 séances en batch | **~2,5 ms** |

> **Chargement, requêtes, entraînement, inférence** : tout est couvert. L'inférence est **quasi-instantanée** (~2 ms) → le prédicteur Streamlit répond en temps réel. Les index MongoDB rendent les requêtes par séance triviales.

---

## Bilan & limites

<div class="cols">
<div>

**Ce qui marche :**

- Pipeline **complet et automatisé** (extract → app), reproductible.
- Régression **solide** : R² = **0,94**.
- Clusters **interprétables** métier.
- Réponses **temps réel** (inférence ~2 ms).

</div>
<div>

**Limites assumées :**

- **NLP data-starved** : texte quasi absent → axe réduit, pas simulé.
- **Spark** freeze sous Windows → repli pandas (l'archi Spark scalerait sur plusieurs athlètes).
- **k = 2 vs k = 4** : arbitrage stat / interprétabilité explicité.

</div>
</div>

**Une bonne démarche data commence par un audit honnête de ce qu'on a vraiment.**

*Merci — place à la démo et aux questions.*
