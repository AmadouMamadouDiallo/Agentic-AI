
import sqlite3
import math

from src.config import DATABASE_PATH
from src.tools.patient_lookup import normalize_patient_id


# ==========================================
# CONFIGURATION DE LA VALIDATION
# ==========================================

REQUIRED_FIELDS = [
    "PatientID",
    "HeightInMeters",
    "WeightInKilograms",
    "BMI"
]

BINARY_FIELDS = [
    "HadHeartAttack",
    "HadAngina",
    "HadStroke",
    "HadAsthma",
    "HadSkinCancer",
    "HadCOPD",
    "HadDepressiveDisorder",
    "HadKidneyDisease",
    "HadArthritis",
    "HadDiabetes",
    "DifficultyWalking",
    "DifficultyDressingBathing",
    "DifficultyErrands",
    "DifficultyConcentrating",
    "DeafOrHardOfHearing",
    "BlindOrVisionDifficulty"
]

BMI_TOLERANCE = 0.5


# ==========================================
# FONCTIONS UTILITAIRES
# ==========================================

def is_missing(value):
    """Vérifie si une valeur est manquante ou NaN."""

    if value is None:
        return True

    if isinstance(value, str):
        return value.strip() == ""

    if isinstance(value, float):
        return math.isnan(value)

    return False


def safe_float(value):
    """Convertit une valeur en float fini."""

    if is_missing(value):
        return None

    try:
        number = float(value)

        if not math.isfinite(number):
            return None

        return number

    except (TypeError, ValueError):
        return None


def add_issue(issues, severity, field, message):
    """Ajoute un problème de validation au rapport."""

    issues.append({
        "severity": severity,
        "field": field,
        "message": message
    })


# ==========================================
# VALIDATION DES VALEURS NUMÉRIQUES
# ==========================================

def validate_measurements(patient, issues):
    """Vérifie la cohérence entre taille, poids et IMC."""

    numeric_fields = [
        "HeightInMeters",
        "WeightInKilograms",
        "BMI"
    ]

    converted = {}

    for field in numeric_fields:

        value = patient.get(field)

        if is_missing(value):
            add_issue(
                issues,
                "warning",
                field,
                "Measurement is missing."
            )
            continue

        converted_value = safe_float(value)

        if converted_value is None:
            add_issue(
                issues,
                "error",
                field,
                "Measurement must be a finite numeric value."
            )
            continue

        converted[field] = converted_value

    # Validation de la taille
    height = converted.get("HeightInMeters")

    if height is not None and height <= 0:
        add_issue(
            issues,
            "error",
            "HeightInMeters",
            "Height must be greater than zero."
        )

    # Validation du poids
    weight = converted.get("WeightInKilograms")

    if weight is not None and weight <= 0:
        add_issue(
            issues,
            "error",
            "WeightInKilograms",
            "Weight must be greater than zero."
        )

    # Validation de l'IMC
    recorded_bmi = converted.get("BMI")

    if recorded_bmi is not None and recorded_bmi <= 0:
        add_issue(
            issues,
            "error",
            "BMI",
            "BMI must be greater than zero."
        )

    # Contrôle de cohérence de l'IMC
    if (
        height is not None
        and weight is not None
        and recorded_bmi is not None
        and height > 0
        and weight > 0
        and recorded_bmi > 0
    ):

        calculated_bmi = weight / (height ** 2)
        difference = abs(calculated_bmi - recorded_bmi)

        if difference > BMI_TOLERANCE:
            add_issue(
                issues,
                "warning",
                "BMI",
                (
                    f"Recorded BMI ({recorded_bmi:.2f}) differs "
                    f"from calculated BMI ({calculated_bmi:.2f}). "
                    f"Difference: {difference:.2f}."
                )
            )


# ==========================================
# VALIDATION DES CHAMPS BINAIRES
# ==========================================

def validate_binary_fields(patient, issues):
    """
    Vérifie les champs binaires.

    Accepte :
    - Numérique : 0 / 1
    - Texte : Yes / No
    - Booléen : True / False

    Gère aussi HadDiabetes, qui utilise des valeurs Yes/No
    dans le dataset actuel.
    """

    for field in BINARY_FIELDS:

        if field not in patient:
            continue

        value = patient[field]

        if is_missing(value):
            add_issue(
                issues,
                "warning",
                field,
                "Binary value is missing."
            )
            continue

        # Valeurs booléennes
        if isinstance(value, bool):
            continue

        # Valeurs numériques
        if isinstance(value, (int, float)):
            if value in [0, 1] and math.isfinite(float(value)):
                continue

        # Valeurs texte
        if isinstance(value, str):

            normalized = value.strip().lower()

            if normalized in [
                "0", "1", "0.0", "1.0",
                "yes", "no", "true", "false"
            ]:
                continue

        add_issue(
            issues,
            "error",
            field,
            f"Unexpected binary value: {value}"
        )


# ==========================================
# VALIDATION DES DONNÉES PATIENT
# ==========================================

def validate_data(patient_id):
    """
    Valide la qualité et la cohérence du dossier d'un patient.

    Cette fonction est en lecture seule et ne modifie jamais la base.
    """

    # 1. Valide et normalise l'identifiant patient
    normalized_id = normalize_patient_id(patient_id)

    if normalized_id is None:
        return {
            "status": "invalid_input",
            "message": "A valid positive integer patient ID is required.",
            "validation_report": None
        }

    # 2. Vérification de la disponibilité de la base
    if not DATABASE_PATH.exists():
        return {
            "status": "database_not_found",
            "message": "The patient database does not exist.",
            "validation_report": None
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
                    "validation_report": None
                }

            # 4. Récupération du schéma de la base
            cursor.execute("PRAGMA table_info(patients)")

            available_columns = {
                column["name"]
                for column in cursor.fetchall()
            }

            # 5. Vérification des champs obligatoires du schéma
            schema_issues = []

            for field in REQUIRED_FIELDS + BINARY_FIELDS:

                if field not in available_columns:
                    add_issue(
                        schema_issues,
                        "error",
                        field,
                        "Expected field does not exist in the database."
                    )

            # 6. Récupération du patient
            cursor.execute("""
                SELECT *
                FROM patients
                WHERE PatientID = ?
                LIMIT 1
            """, (normalized_id,))

            result = cursor.fetchone()

        # 7. Gestion d'un patient inconnu
        if result is None:
            return {
                "status": "not_found",
                "message": f"No patient found with ID: {normalized_id}.",
                "validation_report": None
            }

        patient = dict(result)

        # 8. Initialisation du rapport de validation
        issues = schema_issues.copy()

        # 9. Vérification des valeurs obligatoires
        for field in REQUIRED_FIELDS:

            if field in patient and is_missing(patient[field]):
                add_issue(
                    issues,
                    "warning",
                    field,
                    "Required field is missing."
                )

        # 10. Validation des mesures
        validate_measurements(patient, issues)

        # 11. Validation des champs binaires
        validate_binary_fields(patient, issues)

        # 12. Comptage des problèmes
        error_count = sum(
            issue["severity"] == "error"
            for issue in issues
        )

        warning_count = sum(
            issue["severity"] == "warning"
            for issue in issues
        )

        # 13. Détermination du statut de validation
        if error_count > 0:
            validation_status = "invalid"

        elif warning_count > 0:
            validation_status = "valid_with_warnings"

        else:
            validation_status = "valid"

        validation_report = {
            "patient_id": normalized_id,
            "validation_status": validation_status,
            "total_issues": len(issues),
            "error_count": error_count,
            "warning_count": warning_count,
            "issues": issues,
            "database_modified": False
        }

        return {
            "status": "success",
            "message": "Data validation completed.",
            "validation_report": validation_report
        }

    except sqlite3.Error:
        return {
            "status": "database_error",
            "message": "An error occurred while validating patient data.",
            "validation_report": None
        }


# ==========================================
# TEST MANUEL
# ==========================================

if __name__ == "__main__":

    print("\n========== DATA VALIDATION TEST ==========")

    # Test 1 : patient existant
    print("\nTest 1 - Existing patient")
    print(validate_data(1))

    # Test 2 : patient inconnu
    print("\nTest 2 - Unknown patient")
    print(validate_data(999999999))

    # Test 3 : identifiant patient invalide
    print("\nTest 3 - Invalid patient ID")
    print(validate_data("abc"))

    # Test 4 : entrée vide
    print("\nTest 4 - Empty input")
    print(validate_data(None))

    print("\n========== END OF TESTS ==========")
