
import sqlite3
import math

from src.config import DATABASE_PATH
from src.tools.patient_lookup import normalize_patient_id


# ==========================================
# CONFIGURATION DE L'ANALYSE
# ==========================================

CONDITION_FIELDS = {
    "cardiovascular": [
        "HadHeartAttack",
        "HadAngina",
        "HadStroke"
    ],

    "other_conditions": [
        "HadAsthma",
        "HadSkinCancer",
        "HadCOPD",
        "HadDepressiveDisorder",
        "HadKidneyDisease",
        "HadArthritis",
        "HadDiabetes"
    ],

    "functional_difficulties": [
        "DifficultyWalking",
        "DifficultyDressingBathing",
        "DifficultyErrands",
        "DifficultyConcentrating",
        "DeafOrHardOfHearing",
        "BlindOrVisionDifficulty"
    ]
}

GENERAL_FIELDS = [
    "AgeCategory",
    "Sex",
    "GeneralHealth"
]

BMI_FIELDS = [
    "HeightInMeters",
    "WeightInKilograms",
    "BMI"
]

DESCRIPTIVE_FIELDS = [
    "SmokerStatus",
    "ECigaretteUsage",
    "AlcoholDrinkers",
]


# ==========================================
# INTERPRÉTATION DES VALEURS
# ==========================================

def interpret_binary_value(value):
    """
    Interprète une réponse binaire ou Yes/No.

    Renvoie :
        reported_yes
        reported_no
        unknown_or_missing
    """

    if value is None:
        return "unknown_or_missing"

    if isinstance(value, bool):
        return "reported_yes" if value else "reported_no"

    if isinstance(value, (int, float)):

        if not math.isfinite(float(value)):
            return "unknown_or_missing"

        if value == 1:
            return "reported_yes"

        if value == 0:
            return "reported_no"

        return "unknown_or_missing"

    if isinstance(value, str):

        normalized = value.strip().lower()

        if normalized in ["yes", "y", "true", "1", "1.0"]:
            return "reported_yes"

        if normalized in ["no", "n", "false", "0", "0.0"]:
            return "reported_no"

        return "unknown_or_missing"

    return "unknown_or_missing"


# ==========================================
# ANALYSE DES CONDITIONS DÉCLARÉES
# ==========================================

def analyze_reported_fields(patient_data, fields, available_columns=None):
    """
    Compte les réponses positives, négatives et inconnues.

    Les valeurs sont interprétées comme des réponses déclarées dans le dataset,
    pas comme des diagnostics médicalement confirmés.
    """

    positive = []
    negative = []
    missing = []
    per_field = {}
    available_columns = set(patient_data.keys() if available_columns is None else available_columns)

    for field in fields:
        column_available = field in available_columns
        value = patient_data.get(field) if column_available else None
        interpretation = (
            interpret_binary_value(value)
            if column_available else "column_not_available"
        )

        per_field[field] = {
            "raw_value": value,
            "interpretation": interpretation,
            "column_available": column_available,
        }

        if interpretation == "reported_yes":
            positive.append(field)
        elif interpretation == "reported_no":
            negative.append(field)
        else:
            # Les valeurs manquantes et les colonnes absentes sont toutes deux inconnues pour les comptes,
            # mais restent distinguables dans l'audit champ par champ.
            missing.append(field)

    return {
        "reported_yes": positive,
        "reported_no": negative,
        "unknown_or_missing": missing,
        "positive_count": len(positive),
        "negative_count": len(negative),
        "unknown_count": len(missing),
        "fields": per_field,
    }


# ==========================================
# ANALYSE DE L'IMC
# ==========================================

def safe_float(value):
    """Convertit une valeur en float fini, sinon renvoie None."""

    try:
        if value is None:
            return None

        number = float(value)

        if not math.isfinite(number):
            return None

        return number

    except (TypeError, ValueError):
        return None


def analyze_bmi(patient_data):
    """
    Calcule l'IMC et le compare à l'IMC enregistré.

    Aucune catégorie d'IMC ni aucun diagnostic médical n'est généré.
    """

    height = safe_float(patient_data.get("HeightInMeters"))
    weight = safe_float(patient_data.get("WeightInKilograms"))
    recorded_bmi = safe_float(patient_data.get("BMI"))

    # Arrondit les mesures affichées pour éviter les artefacts de virgule flottante
    # du dataset source (par exemple 1.70000004768372).
    # Garde la précision d'origine pour le calcul de l'IMC ci-dessous.
    result = {
        "height_m": round(height, 2) if height is not None else None,
        "weight_kg": round(weight, 2) if weight is not None else None,
        "recorded_bmi": round(recorded_bmi, 2) if recorded_bmi is not None else None,
        "calculated_bmi": None,
        "difference": None,
        "status": "not_available"
    }

    # Vérifie si les mesures sont disponibles
    if height is None or weight is None:
        return result

    # Vérifie si les mesures sont physiquement exploitables
    if height <= 0 or weight <= 0:
        result["status"] = "invalid_measurements"
        return result

    # Calcul de l'IMC
    calculated_bmi = round(weight / (height ** 2), 2)

    result["calculated_bmi"] = calculated_bmi
    result["status"] = "calculated"

    # Compare avec l'IMC enregistré quand il est disponible
    if recorded_bmi is not None:

        result["difference"] = round(
            calculated_bmi - recorded_bmi, 2
        )

    return result


# ==========================================
# ANALYSE PRINCIPALE DES DONNÉES
# ==========================================

def data_analysis(patient_id):
    """
    Réalise une analyse descriptive du dossier d'un patient dans le dataset.

    Les résultats sont descriptifs et ne doivent pas être interprétés
    comme des diagnostics médicaux ou des prédictions de risque clinique.
    """

    # 1. Valide et normalise l'identifiant patient
    normalized_id = normalize_patient_id(patient_id)

    if normalized_id is None:
        return {
            "status": "invalid_input",
            "message": "A valid positive integer patient ID is required.",
            "analysis": None
        }

    # 2. Vérification de la disponibilité de la base
    if not DATABASE_PATH.exists():
        return {
            "status": "database_not_found",
            "message": "The patient database does not exist.",
            "analysis": None
        }

    try:
        with sqlite3.connect(DATABASE_PATH) as connection:

            connection.row_factory = sqlite3.Row
            cursor = connection.cursor()

            # 3. Vérifie que la table patients existe
            cursor.execute("""
                SELECT name
                FROM sqlite_master
                WHERE type = 'table'
                AND name = 'patients'
            """)

            if cursor.fetchone() is None:
                return {
                    "status": "database_error",
                    "message": "The patients table does not exist.",
                    "analysis": None
                }

            # 4. Récupération des colonnes disponibles
            cursor.execute("PRAGMA table_info(patients)")

            available_columns = {
                column["name"]
                for column in cursor.fetchall()
            }

            if "PatientID" not in available_columns:
                return {
                    "status": "database_error",
                    "message": "The PatientID column is missing.",
                    "analysis": None
                }

            requested_fields = (
                BMI_FIELDS
                + DESCRIPTIVE_FIELDS
                + GENERAL_FIELDS
                + [
                    field
                    for fields in CONDITION_FIELDS.values()
                    for field in fields
                ]
            )

            selected_fields = [
                field for field in requested_fields
                if field in available_columns
            ]

            columns_to_select = ["PatientID"] + selected_fields

            # 5. Récupération des données du patient
            query = f"""
                SELECT {", ".join(columns_to_select)}
                FROM patients
                WHERE PatientID = ?
                LIMIT 1
            """

            cursor.execute(query, (normalized_id,))
            patient = cursor.fetchone()

        # 6. Gestion d'un patient inconnu
        if patient is None:
            return {
                "status": "not_found",
                "message": f"No patient found with ID: {normalized_id}.",
                "analysis": None
            }

        patient_data = dict(patient)

        # 7. Analyse des conditions déclarées
        conditions_analysis = {}

        for category, fields in CONDITION_FIELDS.items():

            conditions_analysis[category] = (
                analyze_reported_fields(patient_data, fields, available_columns)
            )

        # 8. Analyse de l'IMC
        bmi_analysis = analyze_bmi(patient_data)

        # 9. Construction de l'analyse descriptive
        analysis = {
            "bmi_analysis": bmi_analysis,

            "reported_conditions": conditions_analysis,

            "general_information": {
                "age_category": patient_data.get("AgeCategory"),
                "sex": patient_data.get("Sex"),
                "general_health": patient_data.get("GeneralHealth"),
                "fields": {
                    field: {
                        "raw_value": patient_data.get(field),
                        "column_available": field in available_columns,
                        "interpretation": (
                            "reported_value" if field in available_columns and patient_data.get(field) is not None
                            else "unknown_or_missing" if field in available_columns
                            else "column_not_available"
                        ),
                    }
                    for field in GENERAL_FIELDS
                },
            },

            "source_columns": {
                field: {
                    "column_available": field in available_columns,
                    "raw_value": patient_data.get(field),
                }
                for field in requested_fields
            },

            "limitations": [
                "Analysis is based on information available in the dataset.",
                "Health conditions are reported dataset responses, not independently verified diagnoses.",
                "No clinical diagnosis is produced.",
                "No future disease risk is predicted.",
                "Missing or unrecognized information is not interpreted as a negative response.",
                "BMI calculation is descriptive and does not establish a medical diagnosis."
            ]
        }

        return {
            "status": "success",
            "patient_id": normalized_id,
            "message": "Descriptive analysis completed.",
            "analysis": analysis
        }

    except sqlite3.Error:
        return {
            "status": "database_error",
            "message": "An error occurred while analyzing patient data.",
            "analysis": None
        }


# ==========================================
# TEST MANUEL
# ==========================================

if __name__ == "__main__":

    print("\n========== DATA ANALYSIS TEST ==========")

    # Test 1 : patient existant
    print("\nTest 1 - Existing patient")

    result = data_analysis(1)
    print(result)

    # Test 2 : patient inconnu
    print("\nTest 2 - Unknown patient")

    print(data_analysis(999999999))

    # Test 3 : identifiant patient invalide
    print("\nTest 3 - Invalid patient ID")

    print(data_analysis("abc"))

    # Test 4 : entrée vide
    print("\nTest 4 - Empty input")

    print(data_analysis(None))

    # Test 5 : interprétation des valeurs binaires
    print("\nTest 5 - Value interpretation")

    test_values = [1, 0, "Yes", "No", None, float("nan"), "Unknown"]

    for value in test_values:
        print(value, "->", interpret_binary_value(value))

    print("\n========== END OF TESTS ==========")
