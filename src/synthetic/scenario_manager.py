import sqlite3
from src.config import DATABASE_PATH
from src.synthetic.schema import initialize_synthetic_schema
from src.synthetic.generator import build_scenario, persist_scenario
from src.tools.patient_lookup import normalize_patient_id

def generate_for_patient(patient_id, database_path=None):
    db_path = database_path or DATABASE_PATH
    normalized = normalize_patient_id(patient_id)
    if normalized is None:
        return {"status": "invalid_input", "message": "PatientID invalide."}

    initialize_synthetic_schema(db_path)
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT * FROM patients WHERE PatientID = ? LIMIT 1", (normalized,)
        ).fetchone()
        if row is None:
            return {"status": "not_found", "message": "Patient introuvable dans la table source."}
        scenario = build_scenario(dict(row))
        persist_scenario(conn, scenario)
        conn.commit()

    return {
        "status": "success",
        "patient_id": normalized,
        "scenario_id": scenario["scenario_id"],
        "profile_type": scenario["profile"]["profile_type"],
        "reported_conditions": scenario["profile"]["reported_conditions"],
        "lab_count": len(scenario["labs"]),
        "medication_count": len(scenario["medications"]),
        "source": "synthetic_demo",
        "is_synthetic": True,
        "not_for_clinical_use": True,
    }

def generate_for_all_patients(database_path=None, batch_size=1000):
    db_path = database_path or DATABASE_PATH
    initialize_synthetic_schema(db_path)
    generated = 0
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        cursor = conn.execute("SELECT * FROM patients ORDER BY PatientID")
        while True:
            rows = cursor.fetchmany(batch_size)
            if not rows:
                break
            for row in rows:
                scenario = build_scenario(dict(row))
                persist_scenario(conn, scenario)
                generated += 1
            conn.commit()
    return {"status": "success", "patients_generated": generated,
            "source": "synthetic_demo", "is_synthetic": True,
            "not_for_clinical_use": True}
