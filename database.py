"""
Connexion à la base de données MySQL (rhoulami_qos_collector).

Cette base est la même que celle utilisée par :
- L'application Android (via les scripts PHP api_*.php)
- Le pipeline Apache Hop (lecture mesures_finales, écriture kpi_*)

FastAPI ne fait que LIRE les tables kpi_reussite_operateur et
kpi_reussite_ville, déjà calculées par Hop. Aucun calcul de
TE/TC/TR/TMR n'est refait ici.
"""

import os
import mysql.connector
from mysql.connector import Error
from contextlib import contextmanager
from dotenv import load_dotenv
load_dotenv()

# ── Configuration de connexion ──
# En production, ces valeurs doivent venir de variables d'environnement
# (fichier .env), jamais codées en dur dans le code source.
DB_CONFIG = {
    "host": os.getenv("QOS_DB_HOST", "rhoulamikhadija.com"),
    "port": int(os.getenv("QOS_DB_PORT", "3306")),
    "database": os.getenv("QOS_DB_NAME", "rhoulami_qos_collector"),
    "user": os.getenv("QOS_DB_USER", "rhoulami_qos_api_user"),
    "password": os.getenv("QOS_DB_PASS", ""),
}


@contextmanager
def get_db_connection():
    """
    Fournit une connexion MySQL, garantissant sa fermeture
    même en cas d'erreur (context manager).

    Usage:
        with get_db_connection() as conn:
            cursor = conn.cursor(dictionary=True)
            cursor.execute("SELECT ...")
    """
    conn = None
    try:
        conn = mysql.connector.connect(**DB_CONFIG)
        yield conn
    except Error as e:
        raise RuntimeError(f"Erreur de connexion MySQL: {e}")
    finally:
        if conn is not None and conn.is_connected():
            conn.close()


def fetch_all(query: str, params: tuple = ()) -> list[dict]:
    """
    Exécute une requête SELECT et retourne toutes les lignes
    sous forme de liste de dictionnaires (clé = nom de colonne).
    """
    with get_db_connection() as conn:
        cursor = conn.cursor(dictionary=True)
        cursor.execute(query, params)
        rows = cursor.fetchall()
        cursor.close()
        return rows