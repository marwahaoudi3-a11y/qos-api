"""
API d'analyse QoS - Plateforme PFE
====================================

Cette API expose les résultats déjà calculés par le pipeline Apache Hop
(tables kpi_reussite_operateur et kpi_reussite_ville) sous forme de JSON,
consommable par le front-end React.

Chaîne complète :
  App Android -> PHP/MySQL -> Apache Hop -> MySQL (kpi_*) -> CETTE API -> React

Lancement local :
    uvicorn main:app --reload --port 8000

Documentation interactive générée automatiquement par FastAPI :
    http://localhost:8000/docs
"""

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from typing import Optional
from datetime import date
import re
import json
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_recall_fscore_support, accuracy_score
from sklearn.preprocessing import LabelEncoder
from database import fetch_all

app = FastAPI(
    title="QoS API - PFE Rhoulami",
    description="Expose les indicateurs QoS (TE/TC/TR, qualité auditive, TMR) "
                 "calculés par le pipeline Apache Hop à partir des mesures terrain.",
    version="1.0.0",
)

# ── CORS ──
# Nécessaire pour que le front-end React (servi sur un port différent,
# ex: localhost:3000 ou un autre domaine) puisse appeler cette API
# depuis le navigateur sans être bloqué par la politique de sécurité
# "same-origin" des navigateurs.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # En production : remplacer par le vrai domaine du front
    allow_methods=["GET"],
    allow_headers=["*"],
)


# ═══════════════════════════════════════════════════════════
# Endpoint 1 — Résultats globaux par opérateur (TE/TC/TR + TMR + signe)
# ═══════════════════════════════════════════════════════════

@app.get("/api/kpi/reussite")
def get_kpi_reussite(operateur: Optional[str] = Query(None, description="Filtrer par opérateur (ex: 'Orange MA')")):
    """
    Retourne les indicateurs de réussite (TE%, TC%, TR%, TMR, signe comparatif)
    par opérateur, tels que calculés par le pipeline Hop.

    Correspond au tableau "Taux de réussite global par opérateur"
    du rapport de synthèse ANRT.
    """
    query = "SELECT * FROM kpi_reussite_operateur"
    params = ()

    if operateur:
        query += " WHERE operateur = %s"
        params = (operateur,)

    query += " ORDER BY date_calcul DESC, operateur ASC"

    try:
        rows = fetch_all(query, params)
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))

    return {"count": len(rows), "results": rows}


# ═══════════════════════════════════════════════════════════
# Endpoint 2 — Résultats détaillés par ville/site
# ═══════════════════════════════════════════════════════════

@app.get("/api/kpi/par_ville")
def get_kpi_par_ville(
    ville: Optional[str] = Query(None, description="Filtrer par ville (ex: 'Rabat')"),
    operateur: Optional[str] = Query(None, description="Filtrer par opérateur"),
):
    """
    Retourne les indicateurs de réussite (TE%, TC%, TR%) détaillés
    par ville et par opérateur.

    Permet d'alimenter le sélecteur de ville et la carte interactive
    côté front-end.
    """
    query = "SELECT * FROM kpi_reussite_ville WHERE 1=1"
    params = []

    if ville:
        query += " AND site_emission = %s"
        params.append(ville)

    if operateur:
        query += " AND operateur = %s"
        params.append(operateur)

    query += " ORDER BY date_calcul DESC, site_emission ASC, operateur ASC"

    try:
        rows = fetch_all(query, tuple(params))
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))

    return {"count": len(rows), "results": rows}


# ═══════════════════════════════════════════════════════════
# Endpoint 3 — Liste des villes disponibles (pour peupler un menu déroulant)
# ═══════════════════════════════════════════════════════════

@app.get("/api/villes")
def get_villes_disponibles():
    """
    Retourne la liste unique des villes présentes dans les résultats,
    utile pour peupler un sélecteur "Filtrer par ville" côté React,
    sans avoir à coder cette liste en dur dans le front-end.
    """
    query = """
        SELECT DISTINCT site_emission 
        FROM kpi_reussite_ville 
        WHERE site_emission IS NOT NULL AND site_emission != ''
        ORDER BY site_emission ASC
    """
    try:
        rows = fetch_all(query)
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))

    villes = [row["site_emission"] for row in rows]
    return {"count": len(villes), "villes": villes}


# ═══════════════════════════════════════════════════════════
# Endpoint 4 — Liste des opérateurs disponibles
# ═══════════════════════════════════════════════════════════

@app.get("/api/operateurs")
def get_operateurs_disponibles():
    """
    Retourne la liste unique des opérateurs présents dans les résultats.
    """
    query = """
        SELECT DISTINCT operateur 
        FROM kpi_reussite_operateur 
        WHERE operateur IS NOT NULL AND operateur != ''
        ORDER BY operateur ASC
    """
    try:
        rows = fetch_all(query)
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))

    operateurs = [row["operateur"] for row in rows]
    return {"count": len(operateurs), "operateurs": operateurs}


# ═══════════════════════════════════════════════════════════
# Endpoint 5 — Qualité auditive par opérateur
# ═══════════════════════════════════════════════════════════

@app.get("/api/kpi/qualite_auditive")
def get_qualite_auditive(operateur: Optional[str] = Query(None)):
    """
    Retourne la répartition Mauvaise/Médiocre/Acceptable/Parfaite
    par opérateur, calculée par le pipeline Hop.
    """
    query = "SELECT * FROM kpi_qualite_auditive"
    params = ()
    if operateur:
        query += " WHERE operateur = %s"
        params = (operateur,)
    query += " ORDER BY date_calcul DESC, operateur ASC"

    try:
        rows = fetch_all(query, params)
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))

    return {"count": len(rows), "results": rows}


# ═══════════════════════════════════════════════════════════
# Endpoint 6 — Mesures géolocalisées (pour la carte interactive)
# ═══════════════════════════════════════════════════════════

@app.get("/api/carte/mesures")
def get_mesures_carte(
    operateur: Optional[str] = Query(None),
    ville: Optional[str] = Query(None),
):
    """
    Retourne les mesures disposant de coordonnées GPS valides, pour
    affichage sur la carte interactive React (Leaflet).

    Le parsing des coordonnées (format 'DD°MM'SS'';decimal' stocké
    par l'app Android) est fait ici en Python, directement sur les
    données les plus récentes de mesures_finales — donc toujours à
    jour, sans étape intermédiaire à relancer manuellement.
    """
    query = """
        SELECT mesure, operateur, site_emission, duree, quality_pesq,
               signal_strength, date_mesure, latitude, longitude
        FROM mesures_finales
        WHERE 1=1
    """
    params = []
    if operateur:
        query += " AND operateur = %s"
        params.append(operateur)
    if ville:
        query += " AND site_emission = %s"
        params.append(ville)

    try:
        rows = fetch_all(query, tuple(params))
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))

    points = []
    for row in rows:
        lat = _extraire_decimal_gps(row.get("latitude"))
        lon = _extraire_decimal_gps(row.get("longitude"))
        if lat is None or lon is None:
            continue
        points.append({
            "mesure": row["mesure"],
            "operateur": row["operateur"],
            "site_emission": row["site_emission"],
            "duree": row["duree"],
            "quality_pesq": row["quality_pesq"],
            "signal_strength": row["signal_strength"],
            "date_mesure": row["date_mesure"],
            "latitude": lat,
            "longitude": lon,
        })

    return {"count": len(points), "results": points}


def _charger_dataframe_mesures():
    """
    Charge mesures_finales et prépare un DataFrame nettoyé, prêt
    pour les modèles scikit-learn. Toujours basé sur les données
    les plus récentes de la base (aucun calcul mis en cache).
    """
    rows = fetch_all("""
        SELECT mesure, service, operateur, site_emission, duree,
               quality_pesq, signal_strength, min_signal, max_signal,
               avg_signal, latitude, longitude, date_mesure
        FROM mesures_finales
    """)
    df = pd.DataFrame(rows)
    if df.empty:
        return df

    for col in ["duree", "signal_strength", "min_signal", "max_signal", "avg_signal"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["score_pesq"] = df["quality_pesq"].apply(
        lambda t: float(m.group(1).replace(",", "."))
        if (m := re.search(r"\(([\d,\.]+)\)", t or "")) else np.nan
    )

    return df


# ═══════════════════════════════════════════════════════════
# Endpoint 7 — Détection d'anomalies, calculée EN DIRECT
# (Isolation Forest, ré-entraîné à chaque appel sur les données
#  les plus récentes — aucune table intermédiaire, aucun script
#  à relancer manuellement après une nouvelle collecte)
# ═══════════════════════════════════════════════════════════

@app.get("/api/ml/anomalies")
def get_ml_anomalies(only_anomalies: bool = Query(False)):
    df = _charger_dataframe_mesures()
    if df.empty:
        return {"count": 0, "results": []}

    features = ["signal_strength", "duree", "score_pesq"]
    df_features = df[features].copy()
    for col in features:
        df_features[col] = df_features[col].fillna(df_features[col].median())

    if len(df_features) < 5:
        # Trop peu de mesures pour qu'Isolation Forest soit pertinent :
        # on retourne les mesures avec un score neutre plutôt que
        # de faire tourner un modèle non significatif.
        df["score_anomalie"] = None
        df["est_anomalie"] = 0
    else:
        modele = IsolationForest(n_estimators=100, contamination="auto", random_state=42)
        labels = modele.fit_predict(df_features)
        df["est_anomalie"] = (labels == -1).astype(int)
        df["score_anomalie"] = modele.decision_function(df_features)

    results = []
    for _, row in df.iterrows():
        if only_anomalies and row["est_anomalie"] != 1:
            continue
        lat = _extraire_decimal_gps(row.get("latitude"))
        lon = _extraire_decimal_gps(row.get("longitude"))
        results.append({
            "mesure": row["mesure"],
            "operateur": row["operateur"],
            "site_emission": row["site_emission"],
            "latitude": lat,
            "longitude": lon,
            "signal_strength": None if pd.isna(row["signal_strength"]) else float(row["signal_strength"]),
            "duree": None if pd.isna(row["duree"]) else int(row["duree"]),
            "score_anomalie": None if row["score_anomalie"] is None or pd.isna(row["score_anomalie"]) else float(row["score_anomalie"]),
            "est_anomalie": int(row["est_anomalie"]),
        })

    results.sort(key=lambda r: (r["score_anomalie"] is None, r["score_anomalie"] or 0))
    return {"count": len(results), "results": results}


# ═══════════════════════════════════════════════════════════
# Endpoint 8 — Classification de la qualité, calculée EN DIRECT
# (Random Forest, ré-entraîné à chaque appel)
# ═══════════════════════════════════════════════════════════

@app.get("/api/ml/classification")
def get_ml_classification():
    df = _charger_dataframe_mesures()
    if df.empty:
        return {"available": False, "result": {"message": "Aucune mesure disponible dans mesures_finales."}}

    def classer(duree):
        if pd.isna(duree):
            return None
        if duree <= 5:
            return "TE"
        elif duree < 120:
            return "TC"
        return "TR"

    df["classe"] = df["duree"].apply(classer)
    df_ml = df.dropna(subset=["classe", "signal_strength", "duree"])

    if len(df_ml) < 10 or df_ml["classe"].nunique() < 2:
        return {
            "available": True,
            "result": {
                "accuracy": None, "precision_moyenne": None,
                "recall_moyen": None, "f1_moyen": None,
                "feature_importances": None,
                "message": f"Volume de données insuffisant pour un entraînement fiable "
                           f"({len(df_ml)} mesure(s) exploitable(s), {df_ml['classe'].nunique()} "
                           f"catégorie(s) représentée(s) — minimum recommandé : 10 mesures et "
                           f"2 catégories).",
            },
        }

    features = ["signal_strength", "min_signal", "max_signal", "avg_signal"]
    df_ml = df_ml.copy()
    df_ml[features] = df_ml[features].fillna(df_ml[features].median())

    encoder = LabelEncoder()
    y = encoder.fit_transform(df_ml["classe"])
    X = df_ml[features]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42,
        stratify=y if len(set(y)) > 1 else None,
    )

    modele = RandomForestClassifier(n_estimators=100, random_state=42)
    modele.fit(X_train, y_train)
    y_pred = modele.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="macro", zero_division=0
    )
    importances = dict(zip(features, modele.feature_importances_.tolist()))

    return {
        "available": True,
        "result": {
            "accuracy": float(accuracy),
            "precision_moyenne": float(precision),
            "recall_moyen": float(recall),
            "f1_moyen": float(f1),
            "feature_importances": importances,
            "message": None,
            "nb_mesures_entrainement": len(df_ml),
        },
    }


# ═══════════════════════════════════════════════════════════
# Endpoint 9 — Liste des technologies réseau disponibles
# ═══════════════════════════════════════════════════════════

@app.get("/api/services")
def get_services_disponibles():
    """Retourne la liste unique des technologies réseau (2G/3G/4G/5G) présentes."""
    query = """
        SELECT DISTINCT service FROM mesures_finales
        WHERE service IS NOT NULL AND service != ''
        ORDER BY service ASC
    """
    try:
        rows = fetch_all(query)
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    return {"count": len(rows), "services": [r["service"] for r in rows]}


# ═══════════════════════════════════════════════════════════
# Endpoint — Liste des campagnes disponibles
# Une campagne = un jour de mesure distinct (1 journée terrain)
# Pas besoin d'une colonne dédiée : date_mesure joue ce rôle.
# ═══════════════════════════════════════════════════════════

@app.get("/api/campagnes")
def get_campagnes():
    """
    Retourne la liste des journées de mesure disponibles dans
    mesures_finales, chacune représentant une campagne terrain.

    Format retourné :
      date_mesure  : "30-06-2026"   (identifiant de la campagne)
      nb_mesures   : nombre total d'appels effectués ce jour
      nb_operateurs: nombre d'opérateurs distincts testés
      nb_villes    : nombre de villes/sites distincts couverts
    """
    query = """
        SELECT
            date_mesure,
            COUNT(*)                        AS nb_mesures,
            COUNT(DISTINCT operateur)       AS nb_operateurs,
            COUNT(DISTINCT site_emission)   AS nb_villes
        FROM mesures_finales
        WHERE date_mesure IS NOT NULL AND date_mesure != ''
        GROUP BY date_mesure
        ORDER BY date_mesure ASC
    """
    try:
        rows = fetch_all(query)
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))

    return {"count": len(rows), "campagnes": rows}


# ═══════════════════════════════════════════════════════════
# Helpers internes — parsing pour le calcul dynamique filtré
# ═══════════════════════════════════════════════════════════

def _classer_te_tc_tr(duree) -> str:
    """Reproduit la classification ANRT (cf. pipeline Apache Hop)."""
    if duree is None:
        return None
    try:
        d = float(duree)
    except (TypeError, ValueError):
        return None
    if d <= 5:
        return "TE"
    if d < 120:
        return "TC"
    return "TR"


def _extraire_qa_categorie(quality_pesq: str) -> Optional[str]:
    """Extrait 'Acceptable' depuis '4- Acceptable (3,59)'."""
    if not quality_pesq:
        return None
    match = re.match(r"\d+-\s*([A-Za-zÀ-ÿ]+)", quality_pesq)
    return match.group(1) if match else None


def _parse_date_mesure(date_str: str):
    """Convertit 'dd-mm-yyyy' (format stocké par l'app) en objet date."""
    if not date_str:
        return None
    try:
        d, m, y = date_str.split("-")
        return date(int(y), int(m), int(d))
    except (ValueError, AttributeError):
        return None


def _extraire_decimal_gps(champ: str):
    """
    Le champ latitude/longitude est stocké au format
    'DD°MM'SS'';decimal' (ex: "31°39'36'';31.660021666666662").
    On extrait uniquement la partie décimale après le dernier ';'.
    Retourne None si absent, vide, ou mal formé.
    """
    if not champ or not isinstance(champ, str):
        return None
    parts = champ.split(";")
    if len(parts) < 2:
        return None
    try:
        val = float(parts[-1])
        # Filtre les valeurs aberrantes (placeholder type "--" mal
        # converties, ou 0.0 par défaut sur certains terminaux)
        if val == 0.0:
            return None
        return val
    except (ValueError, IndexError):
        return None


# ═══════════════════════════════════════════════════════════
# Endpoint 10 — Indicateurs recalculés à la volée avec filtres avancés
# ═══════════════════════════════════════════════════════════
#
# Contrairement à /api/kpi/reussite (qui lit des résultats déjà
# agrégés par Apache Hop, figés jusqu'au prochain lancement manuel
# du pipeline), cet endpoint recalcule TE/TC/TR et la qualité
# auditive en Python, directement à partir de mesures_finales,
# à chaque appel. Cela permet des filtres dynamiques (technologie,
# période, qualité, anomalies) sans dépendre d'un nouveau passage Hop.
# ═══════════════════════════════════════════════════════════

@app.get("/api/kpi/filtre")
def get_kpi_filtre(
    operateur: Optional[str] = Query(None),
    ville: Optional[str] = Query(None),
    service: Optional[str] = Query(None, description="Technologie réseau : 2G, 3G, 4G, 5G"),
    date_debut: Optional[str] = Query(None, description="Format AAAA-MM-JJ"),
    date_fin: Optional[str] = Query(None, description="Format AAAA-MM-JJ"),
    qa_categorie: Optional[str] = Query(None, description="Mauvaise, Médiocre, Acceptable, Parfaite"),
    anomalies_only: bool = Query(False, description="Ne garder que les mesures signalées comme anormales par le ML"),
):
    """
    Recalcule les indicateurs TE/TC/TR et la répartition de qualité
    auditive en appliquant tous les filtres demandés, directement
    sur les données brutes de mesures_finales.
    """
    query = """
        SELECT mesure, operateur, site_emission, service, duree,
               quality_pesq, date_mesure
        FROM mesures_finales
        WHERE 1=1
    """
    params = []

    if operateur:
        query += " AND operateur = %s"
        params.append(operateur)
    if ville:
        query += " AND site_emission = %s"
        params.append(ville)
    if service:
        query += " AND service = %s"
        params.append(service)

    try:
        rows = fetch_all(query, tuple(params))
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))

    # ── Filtres appliqués en Python (date_mesure et qa_categorie ne
    #    sont pas dans un format directement filtrable en SQL ici,
    #    le format dd-mm-yyyy stocké par l'app n'est pas trié
    #    nativement comme une vraie date par MySQL) ──
    debut = date.fromisoformat(date_debut) if date_debut else None
    fin = date.fromisoformat(date_fin) if date_fin else None

    filtered_rows = []
    for row in rows:
        d = _parse_date_mesure(row.get("date_mesure"))
        if debut and (d is None or d < debut):
            continue
        if fin and (d is None or d > fin):
            continue

        cat = _extraire_qa_categorie(row.get("quality_pesq"))
        if qa_categorie and cat != qa_categorie:
            continue

        row["_classification"] = _classer_te_tc_tr(row.get("duree"))
        row["_qa_categorie"] = cat
        filtered_rows.append(row)

    # ── Filtre anomalies : croise avec ml_anomalies si demandé ──
    if anomalies_only:
        try:
            anomalies = fetch_all(
                "SELECT mesure FROM ml_anomalies WHERE est_anomalie = 1"
            )
            mesures_anormales = {str(a["mesure"]) for a in anomalies}
        except RuntimeError as e:
            raise HTTPException(status_code=503, detail=str(e))
        filtered_rows = [
            r for r in filtered_rows if str(r["mesure"]) in mesures_anormales
        ]

    # ── Agrégation par opérateur (TE/TC/TR + qualité auditive) ──
    par_operateur = {}
    for row in filtered_rows:
        op = row["operateur"] or "Inconnu"
        if op not in par_operateur:
            par_operateur[op] = {
                "operateur": op, "total_mesures": 0,
                "nb_TE": 0, "nb_TC": 0, "nb_TR": 0,
                "nb_mauvaise": 0, "nb_mediocre": 0,
                "nb_acceptable": 0, "nb_parfaite": 0,
            }
        bucket = par_operateur[op]
        bucket["total_mesures"] += 1

        if row["_classification"] == "TE":
            bucket["nb_TE"] += 1
        elif row["_classification"] == "TC":
            bucket["nb_TC"] += 1
        elif row["_classification"] == "TR":
            bucket["nb_TR"] += 1

        cat = row["_qa_categorie"]
        if cat == "Mauvaise":
            bucket["nb_mauvaise"] += 1
        elif cat in ("Médiocre", "Mediocre"):
            bucket["nb_mediocre"] += 1
        elif cat == "Acceptable":
            bucket["nb_acceptable"] += 1
        elif cat == "Parfaite":
            bucket["nb_parfaite"] += 1

    # ── Calcul des pourcentages + TMR ──
    resultats = []
    for bucket in par_operateur.values():
        total = bucket["total_mesures"] or 1
        bucket["te_pct"] = round(bucket["nb_TE"] / total * 100, 2)
        bucket["tc_pct"] = round(bucket["nb_TC"] / total * 100, 2)
        bucket["tr_pct"] = round(bucket["nb_TR"] / total * 100, 2)
        bucket["pct_mauvaise"] = round(bucket["nb_mauvaise"] / total * 100, 2)
        bucket["pct_mediocre"] = round(bucket["nb_mediocre"] / total * 100, 2)
        bucket["pct_acceptable"] = round(bucket["nb_acceptable"] / total * 100, 2)
        bucket["pct_parfaite"] = round(bucket["nb_parfaite"] / total * 100, 2)
        resultats.append(bucket)

    tr_values = [r["tr_pct"] for r in resultats]
    tmr = round(sum(tr_values) / len(tr_values), 2) if tr_values else 0

    for r in resultats:
        ratio = (r["tr_pct"] / tmr) if tmr else 0
        if tmr == 0:
            r["signe"] = "="
        elif ratio > 1.05:
            r["signe"] = "+++"
        elif ratio > 1.02:
            r["signe"] = "++"
        elif ratio > 1.01:
            r["signe"] = "+"
        elif ratio >= 0.99:
            r["signe"] = "="
        elif ratio >= 0.98:
            r["signe"] = "-"
        elif ratio >= 0.95:
            r["signe"] = "--"
        else:
            r["signe"] = "---"
        r["tmr"] = tmr

    return {
        "count_mesures": len(filtered_rows),
        "filtres_appliques": {
            "operateur": operateur, "ville": ville, "service": service,
            "date_debut": date_debut, "date_fin": date_fin,
            "qa_categorie": qa_categorie, "anomalies_only": anomalies_only,
        },
        "results": resultats,
    }


# ═══════════════════════════════════════════════════════════
# Endpoint 11 — Qualité auditive croisée Ville x Opérateur
# (reproduit le format du tableau ANRT "Qualité auditive par
#  opérateur et par type de site", avec les villes en lignes)
# ═══════════════════════════════════════════════════════════

@app.get("/api/kpi/qualite_par_ville")
def get_qualite_par_ville(
    operateur: Optional[str] = Query(None),
    ville: Optional[str] = Query(None),
    service: Optional[str] = Query(None),
    date_debut: Optional[str] = Query(None),
    date_fin: Optional[str] = Query(None),
    anomalies_only: bool = Query(False),
):
    """
    Calcule, pour chaque ville et chaque opérateur, la répartition
    Mauvaise/Médiocre/Acceptable/Parfaite, directement depuis
    mesures_finales (calcul à la volée, pas de dépendance Hop).

    Accepte les mêmes filtres que /api/kpi/filtre, afin que ce
    tableau réagisse à la barre de filtres globale de la plateforme
    plutôt que d'afficher systématiquement l'ensemble des données.

    Ajoute une ligne de synthèse "Ensemble des sites" par opérateur,
    calculée sur la totalité des mesures filtrées (pas la moyenne
    des villes).
    """
    query = """
        SELECT mesure, operateur, site_emission, service,
               quality_pesq, date_mesure
        FROM mesures_finales
        WHERE operateur IS NOT NULL AND operateur != ''
    """
    params = []

    if operateur:
        query += " AND operateur = %s"
        params.append(operateur)
    if ville:
        query += " AND site_emission = %s"
        params.append(ville)
    if service:
        query += " AND service = %s"
        params.append(service)

    try:
        rows = fetch_all(query, tuple(params))
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))

    # ── Filtres appliqués en Python (date + anomalies, comme dans
    #    /api/kpi/filtre, pour garder une logique cohérente) ──
    debut = date.fromisoformat(date_debut) if date_debut else None
    fin = date.fromisoformat(date_fin) if date_fin else None

    if anomalies_only:
        try:
            anomalies_rows = fetch_all(
                "SELECT mesure FROM ml_anomalies WHERE est_anomalie = 1"
            )
            mesures_anormales = {str(a["mesure"]) for a in anomalies_rows}
        except RuntimeError as e:
            raise HTTPException(status_code=503, detail=str(e))
    else:
        mesures_anormales = None

    rows_filtrees = []
    for row in rows:
        d = _parse_date_mesure(row.get("date_mesure"))
        if debut and (d is None or d < debut):
            continue
        if fin and (d is None or d > fin):
            continue
        if mesures_anormales is not None and str(row["mesure"]) not in mesures_anormales:
            continue
        rows_filtrees.append(row)

    # ── Comptage par (ville, operateur) + total par opérateur ──
    par_ville_operateur = {}
    par_operateur_total = {}

    def init_bucket():
        return {"total": 0, "mauvaise": 0, "mediocre": 0, "acceptable": 0, "parfaite": 0}

    for row in rows_filtrees:
        v = row["site_emission"] or "Non renseigné"
        op = row["operateur"]
        cat = _extraire_qa_categorie(row.get("quality_pesq"))

        key = (v, op)
        if key not in par_ville_operateur:
            par_ville_operateur[key] = init_bucket()
        if op not in par_operateur_total:
            par_operateur_total[op] = init_bucket()

        for bucket in (par_ville_operateur[key], par_operateur_total[op]):
            bucket["total"] += 1
            if cat == "Mauvaise":
                bucket["mauvaise"] += 1
            elif cat in ("Médiocre", "Mediocre"):
                bucket["mediocre"] += 1
            elif cat == "Acceptable":
                bucket["acceptable"] += 1
            elif cat == "Parfaite":
                bucket["parfaite"] += 1

    def pct(bucket):
        total = bucket["total"] or 1
        return {
            "total_mesures": bucket["total"],
            "mauvaise": round(bucket["mauvaise"] / total * 100, 2),
            "mediocre": round(bucket["mediocre"] / total * 100, 2),
            "acceptable": round(bucket["acceptable"] / total * 100, 2),
            "parfaite": round(bucket["parfaite"] / total * 100, 2),
        }

    operateurs_resultat = sorted(par_operateur_total.keys())
    villes_resultat = sorted({v for (v, _o) in par_ville_operateur.keys()})

    table = {}
    for v in villes_resultat:
        table[v] = {}
        for op in operateurs_resultat:
            bucket = par_ville_operateur.get((v, op))
            table[v][op] = pct(bucket) if bucket else None

    table["Ensemble des sites"] = {
        op: pct(par_operateur_total[op]) for op in operateurs_resultat
    }

    return {
        "operateurs": operateurs_resultat,
        "villes": villes_resultat + ["Ensemble des sites"],
        "table": table,
    }


# ═══════════════════════════════════════════════════════════
# Endpoint de vérification (health check)
# ═══════════════════════════════════════════════════════════

@app.get("/api/health")
def health_check():
    """Vérifie que l'API est démarrée et que la connexion MySQL fonctionne."""
    try:
        fetch_all("SELECT 1 AS ok")
        return {"status": "ok", "database": "connected"}
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=f"Database unreachable: {e}")