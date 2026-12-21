import sqlite3
from src.config import DATABASE_PATH
from src.tools.patient_lookup import normalize_patient_id
from src.synthetic.schema import initialize_synthetic_schema

def get_medications(patient_id):
    """
    Renvoie la disponibilité des vrais médicaments séparément des classes de démo fictives.
    Les classes synthétiques ne sont ni de vraies prescriptions ni des recommandations de traitement.
    """
    normalized_id = normalize_patient_id(patient_id)
    if normalized_id is None:
        return {"status": "invalid_input", "message": "A valid positive integer patient ID is required.",
                "medications": None, "synthetic_medications": []}
    if not DATABASE_PATH.exists():
        return {"status": "database_not_found", "message": "The patient database does not exist.",
                "medications": None, "synthetic_medications": []}

    try:
        initialize_synthetic_schema()
        with sqlite3.connect(DATABASE_PATH) as conn:
            conn.row_factory = sqlite3.Row
            exists = conn.execute(
                "SELECT 1 FROM patients WHERE PatientID = ? LIMIT 1", (normalized_id,)
            ).fetchone()
            if exists is None:
                return {"status": "not_found", "message": f"No patient found with ID: {normalized_id}.",
                        "medications": None, "synthetic_medications": []}
            rows = conn.execute("""
                SELECT condition_field, medication_class, demonstration_note,
                       simulated_status, scenario_id, source, is_synthetic, not_for_clinical_use
                FROM synthetic_medications
                WHERE patient_id = ? ORDER BY id
            """, (normalized_id,)).fetchall()

        synthetic = [dict(row) for row in rows]
        return {
            "status": "synthetic_demo_only" if synthetic else "not_available",
            "patient_id": normalized_id,
            "message": (
                "Les classes ci-dessous sont des exemples fictifs associés au scénario de démonstration."
                if synthetic else
                "Aucun traitement réel n'est documenté. Aucun exemple de médicament synthétique n'a été généré pour ce scénario."
            ),
            "real_data": {
                "status": "not_available",
                "medications": None,
                "source": "patients_dataset",
                "message": "Le dataset initial ne contient pas de prescriptions. Le traitement réel du patient est inconnu."
            },
            "synthetic_data": {
                "status": "available" if synthetic else "no_example_for_profile",
                "medications": synthetic,
                "source": "synthetic_demo",
                "is_synthetic": True,
                "not_for_clinical_use": True,
            },
            "medications": synthetic,
            "synthetic_medications": synthetic,
            "source_limitation": "Ces classes ne représentent pas un traitement réellement prescrit et ne constituent pas une recommandation médicale."
        }
    except sqlite3.Error:
        return {"status": "database_error", "message": "Erreur lors de l'accès à la base.",
                "medications": None, "synthetic_medications": []}

if __name__ == "__main__":
    print(get_medications(1))
