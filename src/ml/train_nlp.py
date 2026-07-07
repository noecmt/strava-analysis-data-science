"""Text processing (NLP) sur les libellés de séances.

⚠️ Limite de données : sur ce compte Strava les descriptions libres sont
quasi toujours vides ; on applique donc le pipeline TF-IDF + clustering au
champ `name` (souvent auto-généré : "Sortie vélo le matin"…). L'objectif est
de démontrer la compétence text-processing (tokenisation → TF-IDF → clustering),
la richesse sémantique du corpus étant assumée comme faible.

Lancement : python -m src.ml.train_nlp
"""
from __future__ import annotations

import sys

import joblib
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer

from config import settings
from src.ml.data import load_workouts

# Petite liste de mots-vides français (sklearn n'en fournit pas).
FRENCH_STOP = [
    "le", "la", "les", "un", "une", "des", "du", "de", "dans", "en", "au", "aux",
    "et", "à", "a", "the", "pour", "sur", "par", "avec", "mon", "ma", "mes",
    "ride", "sortie", "vélo", "velo",  # trop fréquents / peu informatifs
]


def main() -> None:
    for _s in (sys.stdout, sys.stderr):
        try:
            _s.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass

    w = load_workouts()
    texts = w["name"].fillna("").astype(str)
    texts = texts[texts.str.strip() != ""]
    print(f"Corpus : {len(texts)} libellés de séances.")

    vec = TfidfVectorizer(strip_accents="unicode", lowercase=True,
                          stop_words=FRENCH_STOP, min_df=5, ngram_range=(1, 2))
    X = vec.fit_transform(texts)
    print(f"Vocabulaire TF-IDF : {len(vec.vocabulary_)} termes.")

    k = 5
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)

    terms = vec.get_feature_names_out()
    centers = km.cluster_centers_.argsort()[:, ::-1]
    print(f"\n=== {k} clusters de libellés (termes principaux) ===")
    for i in range(k):
        top = ", ".join(terms[ind] for ind in centers[i, :6])
        n = int((km.labels_ == i).sum())
        print(f"  Cluster {i} ({n} séances) : {top}")

    models_dir = settings.ROOT / "models"
    models_dir.mkdir(exist_ok=True)
    joblib.dump({"vectorizer": vec, "kmeans": km}, models_dir / "nlp_model.pkl")
    print("\n✅ Modèle NLP → models/nlp_model.pkl")


if __name__ == "__main__":
    main()
