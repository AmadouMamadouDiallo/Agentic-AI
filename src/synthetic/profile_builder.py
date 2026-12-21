import math

CONDITION_FIELDS = {
    "cardiovascular": ["HadHeartAttack", "HadAngina", "HadStroke"],
    "other_conditions": [
        "HadAsthma", "HadSkinCancer", "HadCOPD", "HadDepressiveDisorder",
        "HadKidneyDisease", "HadArthritis", "HadDiabetes"
    ],
    "functional_difficulties": [
        "DifficultyWalking", "DifficultyDressingBathing", "DifficultyErrands",
        "DifficultyConcentrating", "DeafOrHardOfHearing",
        "BlindOrVisionDifficulty"
    ],
}

def interpret_yes_no(value):
    if value is None:
        return "unknown"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (int, float)):
        if not math.isfinite(float(value)):
            return "unknown"
        if float(value) == 1:
            return "yes"
        if float(value) == 0:
            return "no"
        return "unknown"
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"yes", "y", "true", "1", "1.0"}:
            return "yes"
        if normalized in {"no", "n", "false", "0", "0.0"}:
            return "no"
    return "unknown"

def build_profile(patient_row):
    """Construit un profil de démo uniquement à partir des champs auto-déclarés positifs du dataset."""
    reported_yes = []
    reported_no = []
    unknown = []
    for category, fields in CONDITION_FIELDS.items():
        for field in fields:
            status = interpret_yes_no(patient_row.get(field))
            item = {"field": field, "category": category, "response": status}
            if status == "yes":
                reported_yes.append(item)
            elif status == "no":
                reported_no.append(item)
            else:
                unknown.append(item)

    return {
        "profile_type": (
            "conditions_reported" if reported_yes
            else "no_positive_condition_reported"
        ),
        "reported_conditions": reported_yes,
        "reported_no_conditions": reported_no,
        "unknown_conditions": unknown,
        "functional_difficulties_reported": [
            item["field"] for item in reported_yes
            if item["category"] == "functional_difficulties"
        ],
        "disclaimer": (
            "Profil de démonstration dérivé de réponses auto-déclarées. "
            "Il ne confirme aucun diagnostic."
        ),
    }
