import sqlite3

from src.config import DATABASE_PATH


def normalize_patient_id(patient_id):
    """Normalise un PatientID numérique en entier."""
    if patient_id is None or isinstance(patient_id, bool):
        return None

    value = str(patient_id).strip()
    if not value:
        return None

    try:
        numeric_id = float(value)
        if not numeric_id.is_integer() or numeric_id <= 0:
            return None
        return int(numeric_id)
    except (ValueError, TypeError):
        return None


def _connect():
    """Ouvre la base du projet et s'assure que la table des identités existe."""
    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    connection.execute("""
        CREATE TABLE IF NOT EXISTS patient_identity (
            patient_id INTEGER PRIMARY KEY,
            first_name TEXT NOT NULL,
            last_name TEXT NOT NULL,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (patient_id) REFERENCES patients(PatientID)
        )
    """)
    connection.commit()
    return connection


def patient_lookup(patient_id):
    """Récupère un patient depuis SQLite à partir du PatientID interne."""
    normalized_id = normalize_patient_id(patient_id)
    if normalized_id is None:
        return {
            "status": "invalid_input",
            "message": "A valid positive integer patient ID is required.",
            "patient": None,
        }

    if not DATABASE_PATH.exists():
        return {
            "status": "database_not_found",
            "message": "The patient database does not exist.",
            "patient": None,
        }

    try:
        with _connect() as connection:
            cursor = connection.cursor()
            cursor.execute("""
                SELECT name FROM sqlite_master
                WHERE type = 'table' AND name = 'patients'
            """)
            if cursor.fetchone() is None:
                return {
                    "status": "database_error",
                    "message": "The patients table does not exist.",
                    "patient": None,
                }

            cursor.execute("PRAGMA table_info(patients)")
            columns = [column["name"] for column in cursor.fetchall()]
            if "PatientID" not in columns:
                return {
                    "status": "database_error",
                    "message": "The PatientID column is missing.",
                    "patient": None,
                }

            cursor.execute(
                "SELECT * FROM patients WHERE PatientID = ? LIMIT 1",
                (normalized_id,),
            )
            result = cursor.fetchone()

            if result is None:
                return {
                    "status": "not_found",
                    "message": f"No patient found with ID: {normalized_id}.",
                    "patient": None,
                }

            patient_data = dict(result)
            cursor.execute("""
                SELECT first_name, last_name
                FROM patient_identity
                WHERE patient_id = ?
            """, (normalized_id,))
            identity = cursor.fetchone()

        return {
            "status": "success",
            "message": "Patient successfully retrieved.",
            "patient": patient_data,
            "patient_identity": dict(identity) if identity else None,
        }

    except sqlite3.Error:
        return {
            "status": "database_error",
            "message": "An error occurred while accessing the patient database.",
            "patient": None,
        }


def register_patient_identity(patient_id, first_name, last_name):
    """
    Associe une identité d'affichage saisie manuellement à une ligne existante du dataset.
    La table patients d'origine n'est jamais modifiée.
    """
    normalized_id = normalize_patient_id(patient_id)
    first_name = str(first_name or "").strip()
    last_name = str(last_name or "").strip()

    if normalized_id is None:
        return {"status": "invalid_input", "message": "Identifiant interne invalide."}
    if not first_name or not last_name:
        return {"status": "invalid_input", "message": "Le prénom et le nom sont obligatoires."}
    if len(first_name) > 100 or len(last_name) > 100:
        return {"status": "invalid_input", "message": "Le nom et le prénom sont trop longs."}
    if not DATABASE_PATH.exists():
        return {"status": "database_not_found", "message": "La base patients.db est introuvable."}

    try:
        with _connect() as connection:
            cursor = connection.cursor()
            cursor.execute(
                "SELECT 1 FROM patients WHERE PatientID = ? LIMIT 1",
                (normalized_id,),
            )
            if cursor.fetchone() is None:
                return {
                    "status": "not_found",
                    "message": "Aucun patient du dataset ne correspond à cet identifiant interne.",
                }

            cursor.execute(
                "SELECT 1 FROM patient_identity WHERE patient_id = ?",
                (normalized_id,),
            )
            if cursor.fetchone() is not None:
                return {
                    "status": "already_registered",
                    "message": "Une identité est déjà associée à ce patient. Aucune modification n'a été effectuée.",
                }

            cursor.execute("""
                INSERT INTO patient_identity (patient_id, first_name, last_name)
                VALUES (?, ?, ?)
            """, (normalized_id, first_name, last_name))

        return {
            "status": "success",
            "message": "Identité enregistrée.",
            "patient_id": normalized_id,
            "first_name": first_name,
            "last_name": last_name,
            "full_name": f"{first_name} {last_name}",
        }

    except sqlite3.IntegrityError:
        return {"status": "database_error", "message": "Cette identité n'a pas pu être enregistrée."}
    except sqlite3.Error:
        return {"status": "database_error", "message": "Erreur lors de l'accès à la base de données."}


def search_patients_by_name(query, limit=30):
    """Recherche les identités enregistrées par prénom ou par nom."""
    query = str(query or "").strip()
    if len(query) < 2:
        return []

    if not DATABASE_PATH.exists():
        return []

    try:
        with _connect() as connection:
            rows = connection.execute("""
                SELECT i.patient_id, i.first_name, i.last_name
                FROM patient_identity AS i
                INNER JOIN patients AS p ON p.PatientID = i.patient_id
                WHERE LOWER(i.first_name) LIKE LOWER(?)
                   OR LOWER(i.last_name) LIKE LOWER(?)
                   OR LOWER(i.first_name || ' ' || i.last_name) LIKE LOWER(?)
                ORDER BY i.last_name COLLATE NOCASE, i.first_name COLLATE NOCASE
                LIMIT ?
            """, (f"%{query}%", f"%{query}%", f"%{query}%", int(limit))).fetchall()

        return [
            {
                "patient_id": row["patient_id"],
                "first_name": row["first_name"],
                "last_name": row["last_name"],
                "full_name": f'{row["first_name"]} {row["last_name"]}',
            }
            for row in rows
        ]
    except (sqlite3.Error, TypeError, ValueError):
        return []


if __name__ == "__main__":
    print("patient_lookup.py — use Streamlit to search and register patient identities.")
