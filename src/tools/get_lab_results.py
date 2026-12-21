import sqlite3
from src.config import DATABASE_PATH
from src.tools.patient_lookup import normalize_patient_id
from src.synthetic.schema import initialize_synthetic_schema

def get_lab_results(patient_id):
    """
    Renvoie la disponibilité des données réelles séparément des valeurs de démo synthétiques.
    Le dataset source actuel ne contient aucune vraie mesure de laboratoire.
    """
    normalized_id = normalize_patient_id(patient_id)
    if normalized_id is None:
        return {"status": "invalid_input", "message": "A valid positive integer patient ID is required.",
                "lab_results": None, "synthetic_lab_results": []}
    if not DATABASE_PATH.exists():
        return {"status": "database_not_found", "message": "The patient database does not exist.",
                "lab_results": None, "synthetic_lab_results": []}

    try:
        initialize_synthetic_schema()
        with sqlite3.connect(DATABASE_PATH) as conn:
            conn.row_factory = sqlite3.Row
            exists = conn.execute(
                "SELECT 1 FROM patients WHERE PatientID = ? LIMIT 1", (normalized_id,)
            ).fetchone()
            if exists is None:
                return {"status": "not_found", "message": f"No patient found with ID: {normalized_id}.",
                        "lab_results": None, "synthetic_lab_results": []}
            rows = conn.execute("""
                SELECT analyte, display_name, value, unit, simulated_date,
                       scenario_id, source, is_synthetic, not_for_clinical_use
                FROM synthetic_lab_results
                WHERE patient_id = ? ORDER BY id
            """, (normalized_id,)).fetchall()

        synthetic = [dict(row) for row in rows]
        return {
            "status": "synthetic_demo_only" if synthetic else "not_available",
            "patient_id": normalized_id,
            "message": (
                "Les résultats ci-dessous sont entièrement synthétiques et destinés à la démonstration."
                if synthetic else
                "Aucun résultat biologique réel n'est présent et aucun scénario synthétique n'a encore été généré."
            ),
            "real_data": {
                "status": "not_available",
                "lab_results": None,
                "source": "patients_dataset",
                "message": "Le dataset initial ne contient pas de mesures biologiques détaillées."
            },
            "synthetic_data": {
                "status": "available" if synthetic else "not_generated",
                "lab_results": synthetic,
                "source": "synthetic_demo",
                "is_synthetic": True,
                "not_for_clinical_use": True,
            },
            "lab_results": synthetic,
            "synthetic_lab_results": synthetic,
            "source_limitation": "Les valeurs synthétiques ne sont ni des mesures du patient ni des valeurs de référence clinique."
        }
    except sqlite3.Error:
        return {"status": "database_error", "message": "Erreur lors de l'accès à la base.",
                "lab_results": None, "synthetic_lab_results": []}

if __name__ == "__main__":
    print(get_lab_results(1))
