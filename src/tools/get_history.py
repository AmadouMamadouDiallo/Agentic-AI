
import sqlite3
import math

from src.config import DATABASE_PATH
from src.tools.patient_lookup import normalize_patient_id


# ==========================================
# CHAMPS D'HISTORIQUE
# ==========================================

HISTORY_FIELDS = {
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
    ],

    "lifestyle_factors": [
        "SmokerStatus",
        "ECigaretteUsage",
        "AlcoholDrinkers"
    ]
}


# ==========================================
# INTERPRÉTATION DES VALEURS
# ==========================================

def interpret_value(value):
    """
    Interprète une valeur déclarée dans le dataset.

    Interprétations possibles :
    - reported_yes
    - reported_no
    - reported_value
    - not_reported
    """

    # Valeur manquante
    if value is None:
        return {
            "raw_value": None,
            "interpretation": "not_reported"
        }

    # Valeurs booléennes (avant les valeurs numériques)
    if isinstance(value, bool):
        return {
            "raw_value": value,
            "interpretation": (
                "reported_yes" if value else "reported_no"
            )
        }

    # Valeurs numériques
    if isinstance(value, (int, float)):

        if isinstance(value, float) and math.isnan(value):
            return {
                "raw_value": None,
                "interpretation": "not_reported"
            }

        if value == 1:
            interpretation = "reported_yes"

        elif value == 0:
            interpretation = "reported_no"

        else:
            interpretation = "reported_value"

        return {
            "raw_value": value,
            "interpretation": interpretation
        }

    # Valeurs texte
    if isinstance(value, str):

        normalized_value = value.strip().lower()

        if normalized_value in ["yes", "y", "true", "1", "1.0"]:
            interpretation = "reported_yes"

        elif normalized_value in ["no", "n", "false", "0", "0.0"]:
            interpretation = "reported_no"

        elif normalized_value == "":
            return {
                "raw_value": None,
                "interpretation": "not_reported"
            }

        else:
            interpretation = "reported_value"

        return {
            "raw_value": value,
            "interpretation": interpretation
        }

    return {
        "raw_value": value,
        "interpretation": "reported_value"
    }


# ==========================================
# RÉCUPÉRATION DE L'HISTORIQUE PATIENT
# ==========================================

def get_history(patient_id):
    """
    Récupère les problèmes de santé déclarés, les difficultés fonctionnelles
    et les informations sur le mode de vie.

    Cet outil ne récupère que les informations disponibles dans le dataset.
    Il ne fournit pas d'historique complet ni médicalement vérifié.
    """

    # 1. Normalisation de l'identifiant patient
    normalized_id = normalize_patient_id(patient_id)

    if normalized_id is None:
        return {
            "status": "invalid_input",
            "message": "A valid positive integer patient ID is required.",
            "history": None
        }

    # 2. Vérification de la disponibilité de la base
    if not DATABASE_PATH.exists():
        return {
            "status": "database_not_found",
            "message": "The patient database does not exist.",
            "history": None
        }

    try:
        with sqlite3.connect(DATABASE_PATH) as connection:

            connection.row_factory = sqlite3.Row
            cursor = connection.cursor()

            # 3. Vérification des colonnes disponibles
            cursor.execute("PRAGMA table_info(patients)")
            available_columns = {
                column["name"]
                for column in cursor.fetchall()
            }

            if "PatientID" not in available_columns:
                return {
                    "status": "database_error",
                    "message": "The PatientID column is missing.",
                    "history": None
                }

            # 4. Sélectionne uniquement les champs requis
            requested_fields = [
                field
                for fields in HISTORY_FIELDS.values()
                for field in fields
            ]

            selected_fields = [
                field for field in requested_fields
                if field in available_columns
            ]

            columns_to_select = ["PatientID"] + selected_fields

            query = f"""
                SELECT {", ".join(columns_to_select)}
                FROM patients
                WHERE PatientID = ?
                LIMIT 1
            """

            cursor.execute(query, (normalized_id,))
            patient = cursor.fetchone()

        # 5. Gestion d'un patient inconnu
        if patient is None:
            return {
                "status": "not_found",
                "message": f"No patient found with ID: {normalized_id}.",
                "history": None
            }

        patient_data = dict(patient)

        # 6. Construction de l'historique par catégorie
        history = {}

        for category, fields in HISTORY_FIELDS.items():

            history[category] = {}

            for field in fields:

                if field not in patient_data:
                    history[category][field] = {
                        "raw_value": None,
                        "interpretation": "field_not_available"
                    }
                else:
                    history[category][field] = interpret_value(
                        patient_data[field]
                    )

        # 7. Renvoie le résultat structuré
        return {
            "status": "success",
            "message": "Reported health information retrieved.",
            "patient_id": normalized_id,
            "scope": (
                "Self-reported health information available "
                "in the dataset. This is not a complete or "
                "medically verified clinical history."
            ),
            "history": history
        }

    except sqlite3.Error:
        return {
            "status": "database_error",
            "message": "An error occurred while retrieving patient history.",
            "history": None
        }


# ==========================================
# TEST MANUEL
# ==========================================

if __name__ == "__main__":

    print("\n========== HISTORY TEST ==========")

    # Test 1 : patient existant
    result = get_history(1)

    print("\nTest 1 - Existing patient")
    print("Status:", result["status"])
    print("Patient ID:", result.get("patient_id"))

    if result["status"] == "success":
        for category, fields in result["history"].items():
            print(f"\n{category.upper()}")

            for field, value in fields.items():
                print(
                    f"{field}: {value['raw_value']} "
                    f"-> {value['interpretation']}"
                )

    # Test 2 : patient inconnu
    print("\nTest 2 - Unknown patient")
    print(get_history(999999999))

    # Test 3 : identifiant patient invalide
    print("\nTest 3 - Invalid patient ID")
    print(get_history("abc"))

    # Test 4 : entrée vide
    print("\nTest 4 - Empty input")
    print(get_history(None))

    # Test 5 : interprétation des valeurs
    print("\nTest 5 - Value interpretation")

    test_values = [1, 0, "Yes", "No", None, "Former smoker"]

    for value in test_values:
        print(value, "->", interpret_value(value))

    print("\n========== END OF TESTS ==========")
