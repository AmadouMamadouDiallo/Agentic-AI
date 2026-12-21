import sqlite3
from src.config import DATABASE_PATH

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS synthetic_scenarios (
    scenario_id TEXT PRIMARY KEY,
    patient_id INTEGER NOT NULL,
    profile_type TEXT NOT NULL,
    reported_conditions_json TEXT NOT NULL,
    generator_version TEXT NOT NULL,
    seed INTEGER NOT NULL,
    source TEXT NOT NULL DEFAULT 'synthetic_demo',
    is_synthetic INTEGER NOT NULL DEFAULT 1 CHECK (is_synthetic = 1),
    not_for_clinical_use INTEGER NOT NULL DEFAULT 1 CHECK (not_for_clinical_use = 1),
    generated_at TEXT NOT NULL,
    UNIQUE(patient_id, scenario_id)
);

CREATE TABLE IF NOT EXISTS synthetic_lab_results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    scenario_id TEXT NOT NULL,
    patient_id INTEGER NOT NULL,
    analyte TEXT NOT NULL,
    display_name TEXT NOT NULL,
    value REAL NOT NULL,
    unit TEXT NOT NULL,
    simulated_date TEXT NOT NULL,
    source TEXT NOT NULL DEFAULT 'synthetic_demo',
    is_synthetic INTEGER NOT NULL DEFAULT 1 CHECK (is_synthetic = 1),
    not_for_clinical_use INTEGER NOT NULL DEFAULT 1 CHECK (not_for_clinical_use = 1),
    FOREIGN KEY (scenario_id) REFERENCES synthetic_scenarios(scenario_id)
);

CREATE TABLE IF NOT EXISTS synthetic_medications (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    scenario_id TEXT NOT NULL,
    patient_id INTEGER NOT NULL,
    condition_field TEXT NOT NULL,
    medication_class TEXT NOT NULL,
    demonstration_note TEXT NOT NULL,
    simulated_status TEXT NOT NULL DEFAULT 'example_only',
    source TEXT NOT NULL DEFAULT 'synthetic_demo',
    is_synthetic INTEGER NOT NULL DEFAULT 1 CHECK (is_synthetic = 1),
    not_for_clinical_use INTEGER NOT NULL DEFAULT 1 CHECK (not_for_clinical_use = 1),
    FOREIGN KEY (scenario_id) REFERENCES synthetic_scenarios(scenario_id)
);

CREATE INDEX IF NOT EXISTS idx_synthetic_labs_patient
    ON synthetic_lab_results(patient_id, scenario_id);
CREATE INDEX IF NOT EXISTS idx_synthetic_meds_patient
    ON synthetic_medications(patient_id, scenario_id);
"""

def initialize_synthetic_schema(database_path=None):
    path = database_path or DATABASE_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as conn:
        conn.execute("PRAGMA foreign_keys = ON")
        conn.executescript(SCHEMA_SQL)
        conn.commit()
    return str(path)
