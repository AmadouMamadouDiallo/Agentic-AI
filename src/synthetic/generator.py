import hashlib
import json
import random
from datetime import datetime, timezone

from src.synthetic.profile_builder import build_profile

GENERATOR_VERSION = "1.0.0"
SIMULATED_DATE = "2025-01-15"

# Ce sont des correspondances de scénarios fictifs, pas des recommandations de traitement.
# Les difficultés fonctionnelles et le cancer de la peau ne sont volontairement pas associés
# automatiquement à une classe de médicaments.
MEDICATION_SCENARIOS = {
    "HadDiabetes": [
        ("Antidiabétique oral", "Classe fictive pour démonstration uniquement.")
    ],
    "HadAsthma": [
        ("Traitement inhalé de contrôle", "Classe fictive pour démonstration uniquement.")
    ],
    "HadCOPD": [
        ("Traitement bronchodilatateur inhalé", "Classe fictive pour démonstration uniquement.")
    ],
    "HadDepressiveDisorder": [
        ("Antidépresseur", "Classe fictive pour démonstration uniquement.")
    ],
    "HadArthritis": [
        ("Traitement symptomatique de la douleur", "Classe fictive pour démonstration uniquement.")
    ],
    "HadHeartAttack": [
        ("Prévention cardiovasculaire secondaire", "Classe de scénario fictive, non individualisée.")
    ],
    "HadAngina": [
        ("Traitement anti-angineux", "Classe fictive pour démonstration uniquement.")
    ],
    "HadStroke": [
        ("Prévention secondaire après événement vasculaire", "Classe de scénario fictive, non individualisée.")
    ],
}


def stable_seed(patient_id, scenario_version=GENERATOR_VERSION):
    raw = f"medassist|{patient_id}|{scenario_version}".encode("utf-8")
    seed = int(hashlib.sha256(raw).hexdigest()[:16], 16)

    # SQLite accepte les entiers signés sur 64 bits.
    return seed & ((1 << 63) - 1)


def _clip(value, low, high):
    return round(max(low, min(high, value)), 2)

def _normal(rng, mean, sd, low, high):
    return _clip(rng.gauss(mean, sd), low, high)

def generate_labs(profile, rng):
    """Génère des valeurs de démonstration fictives ; les plages ne sont pas des références cliniques."""
    fields = {x["field"] for x in profile["reported_conditions"]}
    diabetes = "HadDiabetes" in fields
    kidney = "HadKidneyDisease" in fields
    vascular = bool(fields.intersection({"HadHeartAttack", "HadAngina", "HadStroke"}))

    glucose_mean = 132 if diabetes else 94
    glucose_sd = 24 if diabetes else 10
    glucose = _normal(rng, glucose_mean, glucose_sd, 65, 260)

    hba1c_mean = 7.4 if diabetes else 5.3
    hba1c_sd = 1.0 if diabetes else 0.35
    hba1c = _normal(rng, hba1c_mean, hba1c_sd, 4.2, 11.5)

    creat_mean = 1.55 if kidney else 0.90
    creat_sd = 0.35 if kidney else 0.16
    creat = _normal(rng, creat_mean, creat_sd, 0.45, 4.0)

    total_mean = 225 if vascular else 185
    ldl_mean = 145 if vascular else 110
    total = _normal(rng, total_mean, 28, 110, 340)
    ldl = _normal(rng, ldl_mean, 25, 35, 260)
    hdl = _normal(rng, 48, 10, 20, 100)
    triglycerides = _normal(rng, 155 if diabetes else 120, 35, 40, 450)

    return [
        ("glucose", "Glycémie", glucose, "mg/dL"),
        ("hba1c", "HbA1c", hba1c, "%"),
        ("creatinine", "Créatinine", creat, "mg/dL"),
        ("total_cholesterol", "Cholestérol total", total, "mg/dL"),
        ("ldl", "LDL-cholestérol", ldl, "mg/dL"),
        ("hdl", "HDL-cholestérol", hdl, "mg/dL"),
        ("triglycerides", "Triglycérides", triglycerides, "mg/dL"),
    ]

def generate_medications(profile):
    medications = []
    for condition in profile["reported_conditions"]:
        field = condition["field"]
        for medication_class, note in MEDICATION_SCENARIOS.get(field, []):
            medications.append({
                "condition_field": field,
                "medication_class": medication_class,
                "demonstration_note": note,
                "simulated_status": "example_only",
            })
    return medications

def build_scenario(patient_row):
    patient_id = int(patient_row["PatientID"])
    seed = stable_seed(patient_id)
    rng = random.Random(seed)
    profile = build_profile(patient_row)
    labs = generate_labs(profile, rng)
    medications = generate_medications(profile)
    scenario_id = f"demo-v{GENERATOR_VERSION}-patient-{patient_id}"
    return {
        "scenario_id": scenario_id,
        "patient_id": patient_id,
        "profile": profile,
        "labs": labs,
        "medications": medications,
        "seed": seed,
        "generator_version": GENERATOR_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "simulated_date": SIMULATED_DATE,
        "source": "synthetic_demo",
        "is_synthetic": True,
        "not_for_clinical_use": True,
    }

def persist_scenario(connection, scenario):
    """Remplace uniquement le scénario synthétique de ce patient ; ne touche jamais à la table patients."""
    sid = scenario["scenario_id"]
    pid = scenario["patient_id"]
    connection.execute(
        "DELETE FROM synthetic_lab_results WHERE patient_id = ? AND scenario_id = ?",
        (pid, sid),
    )
    connection.execute(
        "DELETE FROM synthetic_medications WHERE patient_id = ? AND scenario_id = ?",
        (pid, sid),
    )
    connection.execute(
        "DELETE FROM synthetic_scenarios WHERE patient_id = ? AND scenario_id = ?",
        (pid, sid),
    )
    connection.execute("""
        INSERT INTO synthetic_scenarios
        (scenario_id, patient_id, profile_type, reported_conditions_json,
         generator_version, seed, source, is_synthetic, not_for_clinical_use, generated_at)
        VALUES (?, ?, ?, ?, ?, ?, 'synthetic_demo', 1, 1, ?)
    """, (
        sid, pid, scenario["profile"]["profile_type"],
        json.dumps(scenario["profile"], ensure_ascii=False),
        scenario["generator_version"], scenario["seed"], scenario["generated_at"],
    ))
    connection.executemany("""
        INSERT INTO synthetic_lab_results
        (scenario_id, patient_id, analyte, display_name, value, unit, simulated_date,
         source, is_synthetic, not_for_clinical_use)
        VALUES (?, ?, ?, ?, ?, ?, ?, 'synthetic_demo', 1, 1)
    """, [
        (sid, pid, code, name, value, unit, scenario["simulated_date"])
        for code, name, value, unit in scenario["labs"]
    ])
    connection.executemany("""
        INSERT INTO synthetic_medications
        (scenario_id, patient_id, condition_field, medication_class,
         demonstration_note, simulated_status, source, is_synthetic, not_for_clinical_use)
        VALUES (?, ?, ?, ?, ?, ?, 'synthetic_demo', 1, 1)
    """, [
        (sid, pid, med["condition_field"], med["medication_class"],
         med["demonstration_note"], med["simulated_status"])
        for med in scenario["medications"]
    ])
    return scenario
