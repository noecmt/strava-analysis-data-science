# ─────────────────────────────────────────────────────
#  Strava Sports Analytics — Makefile
# ─────────────────────────────────────────────────────
# Note : le dev est sous Windows/PowerShell où `make` peut être absent.
# Chaque cible n'est qu'un raccourci — lance la commande python directement
# si besoin (voir README.md).

.PHONY: help install token etl etl-extract etl-transform etl-load \
        eda train app clean

help:
	@echo ""
	@echo "  Strava Sports Analytics — Commandes disponibles"
	@echo "  ───────────────────────────────────────────────"
	@echo "  make install        Installer les dependances"
	@echo "  make token          Autorisation Strava (une fois) -> refresh_token"
	@echo "  make etl            Pipeline complet (extract -> transform -> load)"
	@echo "  make etl-extract    Telecharger les donnees Strava (streams-only)"
	@echo "  make etl-transform  Feature engineering Spark"
	@echo "  make etl-load       Charger dans MongoDB"
	@echo "  make train          Entrainer tous les modeles ML"
	@echo "  make app            Lancer l'interface Streamlit"
	@echo "  make clean          Nettoyer les donnees temporaires"
	@echo ""

# ── Installation ──────────────────────────────────────
install:
	pip install -r requirements.txt

# ── Autorisation Strava (une seule fois) ──────────────
token:
	python -m src.etl.get_token

# ── ETL ───────────────────────────────────────────────
etl: etl-extract etl-transform etl-load
	@echo "Pipeline ETL termine"

etl-extract:
	python -m src.etl.extract_strava

# Version pandas (fiable en local) — calcule les features de séance.
etl-transform:
	python -m src.etl.transform_pandas

# Version Spark « big data » (démo) — même sortie, mais lente sur beaucoup de
# petits fichiers sous Windows. Validée sur échantillon : make etl-transform-spark
etl-transform-spark:
	python -m src.etl.transform_spark

etl-load:
	python -m src.etl.load

# ── ML ────────────────────────────────────────────────
train:
	python -m src.ml.train_rpe
	python -m src.ml.train_cluster
	python -m src.ml.train_nlp
	@echo "Modeles entraines -> dossier models/"

# ── Interface ─────────────────────────────────────────
app:
	streamlit run app/streamlit_app.py

# ── Clean ─────────────────────────────────────────────
clean:
	rm -rf data/raw/streams/*.json
	rm -rf data/processed/*
	@echo "Streams bruts supprimes (activities.json et token cache conserves)"
