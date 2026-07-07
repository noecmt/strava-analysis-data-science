"""Feature engineering PySpark sur les streams Strava.

Cœur "big data" du projet : on explose les séries seconde-par-seconde
(~10M points sur ~1970 séances) en une ligne par seconde, puis on agrège
par séance en features exploitables par les modèles ML.

Entrées :
  - data/raw/streams/*.json   (format Strava key_by_type : {type: {data:[...]}})
  - data/raw/activities.json  (résumés des séances)
Sorties (Parquet dans data/processed/) :
  - workouts.parquet          (métadonnées aplaties, dont relative_effort = cible ML)
  - stream_features.parquet   (features calculées par séance)

Le chargement MongoDB est fait ensuite par src/etl/load.py.

Lancement :
    spark-submit src/etl/transform_spark.py
    (ou simplement : python -m src.etl.transform_spark  — Spark en mode local[*])
"""
from __future__ import annotations

import sys

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (ArrayType, DoubleType, StructField, StructType)

from config import settings

# Bornes des zones de puissance (Coggan, simplifié en 5 zones) en fraction du FTP.
ZONE_BOUNDS = [0.55, 0.75, 0.90, 1.05]  # Z1<.55<Z2<.75<Z3<.90<Z4<1.05<Z5

# Schéma explicite des fichiers streams (format Strava key_by_type). Le fournir
# évite l'inférence de schéma, qui lit les ~1990 fichiers un par un et rend la
# lecture très lente sous Windows. On ne déclare que les types de streams utiles ;
# Spark ignore les autres clés du JSON. Un type absent → struct null → géré.
_STREAM = StructType([StructField("data", ArrayType(DoubleType()), True)])
STREAMS_SCHEMA = StructType([
    StructField("watts", _STREAM, True),
    StructField("heartrate", _STREAM, True),
    StructField("cadence", _STREAM, True),
    StructField("altitude", _STREAM, True),
])


def build_spark() -> SparkSession:
    return (SparkSession.builder
            .appName("StravaTransform")
            .master("local[*]")
            .config("spark.sql.shuffle.partitions", "64")
            .config("spark.driver.memory", "4g")
            .getOrCreate())


def transform_workouts(spark: SparkSession):
    """Aplatit activities.json (schéma REST Strava, à plat) → métadonnées/séance.

    NB : l'API REST nomme la cible `suffer_score` (le MCP l'appelait
    `relative_effort`) — on la renomme `relative_effort` pour rester cohérent
    avec la doc. `weighted_average_watts` = la NP calculée par Strava.
    """
    raw = spark.read.option("multiLine", "true").json(str(settings.ACTIVITIES_FILE))
    return raw.select(
        F.col("id").cast("long").alias("activity_id"),
        F.col("name"),
        F.col("sport_type"),
        F.col("start_date_local").alias("start_date"),
        F.col("distance").cast("double").alias("distance"),
        F.col("moving_time").cast("double").alias("moving_time"),
        F.col("elapsed_time").cast("double").alias("elapsed_time"),
        F.col("total_elevation_gain").cast("double").alias("elevation_gain"),
        F.col("average_speed").cast("double").alias("avg_speed"),
        F.col("max_speed").cast("double").alias("max_speed"),
        F.col("average_cadence").cast("double").alias("avg_cadence"),
        F.col("average_watts").cast("double").alias("avg_watts"),
        F.col("weighted_average_watts").cast("double").alias("np_strava"),
        F.col("max_watts").cast("double").alias("max_watts"),
        F.col("average_heartrate").cast("double").alias("avg_hr"),
        F.col("max_heartrate").cast("double").alias("max_hr"),
        F.col("kilojoules").cast("double").alias("kilojoules"),
        F.col("has_heartrate").alias("has_hr"),
        F.col("device_watts").alias("has_power"),
        F.col("manual").alias("is_manual"),
        F.col("suffer_score").cast("double").alias("relative_effort"),
    )


def explode_streams(spark: SparkSession, sample: int | None = None):
    """Lit les streams et renvoie un DataFrame : 1 ligne = 1 seconde.

    `sample` : ne lire que les N premiers fichiers (smoke test).
    """
    if sample:
        paths = [str(p) for p in sorted(settings.STREAMS_DIR.glob("*.json"))[:sample]]
    else:
        paths = str(settings.STREAMS_DIR / "*.json")
    # L'id de la séance n'est PAS dans le JSON → on l'extrait du nom de fichier.
    raw = (spark.read.schema(STREAMS_SCHEMA).json(paths)
           .withColumn("_file", F.input_file_name())
           .withColumn("activity_id",
                       F.regexp_extract("_file", r"(\d+)\.json", 1).cast("long")))

    # Certains types de streams peuvent manquer (capteur absent). On récupère
    # défensivement chaque array .data ; absent → tableau vide.
    empty = F.array().cast("array<double>")

    def data_of(field: str):
        if field in raw.columns:
            return F.coalesce(F.col(f"{field}.data").cast("array<double>"), empty)
        return empty

    zipped = raw.select(
        "activity_id",
        F.arrays_zip(
            data_of("watts").alias("watts"),
            data_of("heartrate").alias("hr"),
            data_of("cadence").alias("cadence"),
            data_of("altitude").alias("altitude"),
        ).alias("z"),
    )
    # posexplode → t = indice seconde ; on ignore les séances sans aucun point.
    per_sec = (zipped
               .select("activity_id", F.posexplode("z").alias("t", "s"))
               .select(
                   "activity_id", "t",
                   F.col("s.watts").cast("double").alias("watts"),
                   F.col("s.hr").cast("double").alias("hr"),
                   F.col("s.cadence").cast("double").alias("cadence"),
                   F.col("s.altitude").cast("double").alias("altitude"),
               ))
    return per_sec


def compute_features(per_sec, ftp: float):
    """Agrège les points seconde en features par séance.

    Optimisé "single-machine" : aucune fonction Window (qui forcerait un tri
    complet des ~10M lignes). On calcule d'abord t_max par séance (petit
    groupBy), on le rediffuse par jointure broadcast pour découper chaque
    séance en 1re/2e moitié, puis un unique groupBy agrège tout via agrégation
    partielle côté map (shuffle réduit aux ~1300 séances).

    NB : la NP est approximée par (moyenne(watts^4))^0.25 sans lissage 30 s
    (le lissage exigerait une fenêtre glissante ordonnée, trop coûteuse ici).
    La vraie NP de Strava reste disponible dans workouts (`np_strava`) pour
    comparaison / validation.
    """
    tmax = per_sec.groupBy("activity_id").agg(F.max("t").alias("t_max"))
    per_sec = (per_sec.join(F.broadcast(tmax), "activity_id")
               .withColumn("is_first", F.col("t") <= (F.col("t_max") / 2)))

    z1, z2, z3, z4 = (b * ftp for b in ZONE_BOUNDS)

    def frac(cond):
        return F.avg(cond.cast("double"))

    agg = per_sec.groupBy("activity_id").agg(
        F.count(F.lit(1)).alias("n_points"),

        # Puissance
        F.avg("watts").alias("watts_mean"),
        F.stddev_pop("watts").alias("watts_std"),
        F.expr("percentile_approx(watts, 0.95)").alias("watts_p95"),
        F.pow(F.avg(F.pow("watts", F.lit(4.0))), F.lit(0.25)).alias("np_computed"),

        # FC
        F.avg("hr").alias("hr_mean"),
        F.max("hr").alias("hr_max"),
        F.stddev_pop("hr").alias("hr_std"),
        F.expr("percentile_approx(hr, 0.95)").alias("hr_p95"),

        # Cadence
        F.avg("cadence").alias("cadence_mean"),

        # Distribution zones de puissance (% du temps)
        frac(F.col("watts") < F.lit(z1)).alias("pct_z1"),
        frac((F.col("watts") >= F.lit(z1)) & (F.col("watts") < F.lit(z2))).alias("pct_z2"),
        frac((F.col("watts") >= F.lit(z2)) & (F.col("watts") < F.lit(z3))).alias("pct_z3"),
        frac((F.col("watts") >= F.lit(z3)) & (F.col("watts") < F.lit(z4))).alias("pct_z4"),
        frac(F.col("watts") >= F.lit(z4)).alias("pct_z5"),

        # Moitiés de séance (pour dérive / découplage)
        F.avg(F.when(F.col("is_first"), F.col("hr"))).alias("_hr1"),
        F.avg(F.when(~F.col("is_first"), F.col("hr"))).alias("_hr2"),
        F.avg(F.when(F.col("is_first"), F.col("watts"))).alias("_pw1"),
        F.avg(F.when(~F.col("is_first"), F.col("watts"))).alias("_pw2"),
    )

    # Features dérivées
    agg = (agg
           .withColumn("variability_index", F.col("np_computed") / F.col("watts_mean"))
           .withColumn("intensity_factor", F.col("np_computed") / F.lit(ftp))
           .withColumn("tss_computed",
                       (F.col("n_points") * F.col("np_computed") * F.col("intensity_factor"))
                       / (F.lit(ftp) * F.lit(3600.0)) * 100.0)
           .withColumn("efficiency_factor", F.col("np_computed") / F.col("hr_mean"))
           # Dérive cardiaque : delta FC moyenne 2e vs 1re moitié (bpm)
           .withColumn("cardiac_drift", F.col("_hr2") - F.col("_hr1"))
           # Découplage puissance:FC : chute du ratio puissance/FC (% ; + = fatigue)
           .withColumn("decoupling_ratio",
                       ((F.col("_pw1") / F.col("_hr1")) - (F.col("_pw2") / F.col("_hr2")))
                       / (F.col("_pw1") / F.col("_hr1")) * 100.0)
           .drop("_hr1", "_hr2", "_pw1", "_pw2"))
    return agg


def main() -> None:
    import argparse
    for _s in (sys.stdout, sys.stderr):
        try:
            _s.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass

    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=None,
                    help="ne traiter que les N premiers streams (smoke test)")
    args = ap.parse_args()

    out = settings.ROOT / "data" / "processed"
    out.mkdir(parents=True, exist_ok=True)

    spark = build_spark()
    spark.sparkContext.setLogLevel("WARN")

    # NB : on écrit le Parquet via pandas (résultats agrégés = quelques milliers
    # de lignes) plutôt que via le writer Hadoop de Spark, qui exige winutils.exe
    # sous Windows. Le gros calcul (explosion 10M lignes + agrégation) reste Spark.
    print("→ Métadonnées (workouts)…")
    workouts = transform_workouts(spark).toPandas()
    workouts.to_parquet(out / "workouts.parquet", index=False)
    print(f"  {len(workouts)} séances.")

    print("→ Explosion des streams + feature engineering…")
    per_sec = explode_streams(spark, sample=args.sample)
    features = compute_features(per_sec, float(settings.FTP)).toPandas()
    suffix = f" (échantillon {args.sample})" if args.sample else ""
    features.to_parquet(out / "stream_features.parquet", index=False)
    print(f"  features calculées pour {len(features)} séances{suffix}.")

    print("✅ Transform terminé → data/processed/*.parquet")
    spark.stop()


if __name__ == "__main__":
    main()
