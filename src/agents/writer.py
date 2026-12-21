import json
import re
from typing import Literal, Optional

from pydantic import BaseModel, Field

from src.rag.retriever import retrieve_style_profiles


# ============================================================
# 1. CONFIGURATION
# ============================================================

ALLOWED_SOURCE_TOOLS = {
    "patient_lookup",
    "get_history",
    "get_lab_results",
    "get_medications",
    "data_analysis",
    "validate_data",
}

REQUIRED_SECTIONS = [
    "Identification du patient",
    "Informations générales",
    "Conditions de santé rapportées",
    "Indicateurs descriptifs",
    "Résultats biologiques",
    "Médicaments",
    "Qualité des données et limites",
    "Synthèse générale",
]

# Uniquement les champs conservés dans le dataset clinique de 26 colonnes.
DESCRIPTIVE_FIELDS = {
    "SmokerStatus": "Statut tabagique",
    "ECigaretteUsage": "Utilisation de cigarettes électroniques",
    "AlcoholDrinkers": "Consommation d'alcool (valeur brute du dataset)",
}

CONDITION_LABELS = {
    "HadHeartAttack": "infarctus du myocarde",
    "HadAngina": "angine de poitrine",
    "HadStroke": "accident vasculaire cérébral (AVC)",
    "HadAsthma": "asthme",
    "HadSkinCancer": "cancer de la peau",
    "HadCOPD": "bronchopneumopathie chronique obstructive (BPCO)",
    "HadDepressiveDisorder": "trouble dépressif",
    "HadKidneyDisease": "maladie rénale",
    "HadArthritis": "arthrite",
    "HadDiabetes": "diabète",
    "DifficultyWalking": "difficulté à marcher",
    "DifficultyDressingBathing": "difficulté à s'habiller ou à se laver",
    "DifficultyErrands": "difficulté à effectuer des courses ou démarches",
    "DifficultyConcentrating": "difficulté à se concentrer",
    "DeafOrHardOfHearing": "surdité ou difficulté auditive",
    "BlindOrVisionDifficulty": "cécité ou difficulté visuelle",
}

# Traductions limitées aux valeurs effectivement rencontrées et aux catégories
# usuelles du dataset. Toute valeur inconnue est conservée telle quelle.
SOURCE_VALUE_TRANSLATIONS = {
    "Sex": {"Female": "Femme", "Male": "Homme"},
    "AgeCategory": {
        "Age 18 to 24": "18 à 24 ans", "Age 25 to 29": "25 à 29 ans",
        "Age 30 to 34": "30 à 34 ans", "Age 35 to 39": "35 à 39 ans",
        "Age 40 to 44": "40 à 44 ans", "Age 45 to 49": "45 à 49 ans",
        "Age 50 to 54": "50 à 54 ans", "Age 55 to 59": "55 à 59 ans",
        "Age 60 to 64": "60 à 64 ans", "Age 65 to 69": "65 à 69 ans",
        "Age 70 to 74": "70 à 74 ans", "Age 75 to 79": "75 à 79 ans",
        "Age 80 or older": "80 ans ou plus",
    },
    "GeneralHealth": {
        "Excellent": "Excellent", "Very good": "Très bon",
        "Good": "Bon", "Fair": "Passable", "Poor": "Mauvais",
    },
    "SmokerStatus": {
        "Never smoked": "N'a jamais fumé",
        "Former smoker": "Ancien fumeur",
        "Current smoker - now smokes every day": "Fume actuellement, tous les jours",
        "Current smoker - now smokes some days": "Fume actuellement, certains jours",
    },
    "ECigaretteUsage": {
        "Never used e-cigarettes in my entire life": "N'a jamais utilisé de cigarette électronique",
        "Not at all (right now)": "N'en utilise pas actuellement",
        "Use them every day": "En utilise tous les jours",
        "Use them some days": "En utilise certains jours",
    },
}


def format_source_value(field: str, value):
    """Traduit une catégorie connue sans modifier la valeur source originale."""
    if value is None:
        return None
    if field == "AlcoholDrinkers":
        # Le libellé précise déjà qu'il s'agit d'une valeur brute.
        # Ne pas interpréter le codage numérique comme une consommation.
        return value
    return SOURCE_VALUE_TRANSLATIONS.get(field, {}).get(str(value), value)


FUNCTIONAL_FIELDS = {
    "DifficultyWalking",
    "DifficultyDressingBathing",
    "DifficultyErrands",
    "DifficultyConcentrating",
    "DeafOrHardOfHearing",
    "BlindOrVisionDifficulty",
}


def condition_statement(
    label: str,
    present: bool,
    field: Optional[str] = None,
) -> str:
    """Formulation adaptée aux conditions de santé et aux limitations."""
    if field in FUNCTIONAL_FIELDS:
        if present:
            return f"Difficulté rapportée : {label}."
        return f"Aucune difficulté rapportée concernant {label}."

    result = "positif" if present else "négatif"
    # Ne pas utiliser str.capitalize(), qui détruit les acronymes (AVC, BPCO).
    label = label[:1].upper() + label[1:] if label else label
    return (
        f"{label} : résultat {result} "
        "selon les données déclaratives."
    )


# ============================================================
# 2. MODÈLES PYDANTIC
# ============================================================

class ReportSection(BaseModel):
    title: str
    content: str
    status: Literal[
        "available",
        "partially_available",
        "not_available",
        "synthetic_demo_only",
    ]


class ReportClaim(BaseModel):
    text: str
    source_tools: list[str] = Field(default_factory=list)
    source_fields: list[str] = Field(default_factory=list)


class ReportPresentation(BaseModel):
    """Préférences de mise en page autorisées, dérivées des métadonnées RAG génériques."""

    detail_level: Literal["concise", "moderate", "detailed"] = "detailed"
    organization: Literal["section_based", "paragraph_based"] = "section_based"
    structure: Literal["mixed", "presentation_then_course"] = "mixed"
    chronology: Literal["explicit_timeline", "no_clear_timeline"] = "no_clear_timeline"


class WriterReport(BaseModel):
    patient_id: Optional[str] = None
    title: str = "Synthèse des informations de santé"
    sections: list[ReportSection]
    claims: list[ReportClaim] = Field(default_factory=list)
    audit_matrix: list[dict] = Field(default_factory=list)
    audit_summary: dict = Field(default_factory=dict)
    limitations: list[str] = Field(default_factory=list)
    presentation: ReportPresentation = Field(default_factory=ReportPresentation)
    disclaimer: str = (
        "Ce document constitue une synthèse informative fondée sur les "
        "données disponibles. Il ne constitue ni un diagnostic médical "
        "ni une recommandation thérapeutique."
    )


# ============================================================
# 3. PETITES FONCTIONS UTILITAIRES
# ============================================================

def resolve_value(data: dict, dotted_path: str):
    """Résout de façon sûre un chemin pointé dans un dictionnaire imbriqué."""
    current = data

    for part in dotted_path.split("."):
        if not isinstance(current, dict) or part not in current:
            return None
        current = current[part]

    return current


def validate_writer_input(
    patient_id: str,
    objective: str,
    tool_results: dict,
) -> bool:
    if patient_id is None or not str(patient_id).strip():
        raise ValueError("A valid PatientID is required.")

    if not isinstance(objective, str) or not objective.strip():
        raise ValueError("The report objective is required.")

    if not isinstance(tool_results, dict) or not tool_results:
        raise ValueError("Tool results must be a non-empty dictionary.")

    invalid_tools = [
        name for name in tool_results
        if name not in ALLOWED_SOURCE_TOOLS
    ]
    if invalid_tools:
        raise ValueError(f"Unknown source tools: {invalid_tools}")

    lookup = tool_results.get("patient_lookup")

    if not isinstance(lookup, dict) or lookup.get("status") != "success":
        status = (
            lookup.get("status")
            if isinstance(lookup, dict)
            else "invalid"
        )
        raise ValueError(
            f"Cannot write report: patient lookup returned '{status}'."
        )

    patient = lookup.get("patient")

    if not isinstance(patient, dict) or patient.get("PatientID") is None:
        raise ValueError("The patient record is missing or invalid.")

    if str(patient["PatientID"]) != str(patient_id):
        raise ValueError(
            "The retrieved PatientID does not match the requested ID."
        )

    return True


# ============================================================
# 4. RAG — STYLE UNIQUEMENT
# ============================================================

def get_style_profiles() -> list[dict]:
    """
    Récupère les profils de style génériques depuis ChromaDB.

    Seules les métadonnées des profils servent à choisir des réglages de présentation autorisés.
    Le texte récupéré n'est jamais utilisé comme preuve patient ni pour réécrire des faits cliniques.
    """
    query = (
        "Objective clinical report writing, neutral and precise language, "
        "clear section organization, appropriate level of detail, "
        "avoid unsupported chronology."
    )

    try:
        results = retrieve_style_profiles(query=query, k=3)
    except Exception as error:
        print(
            "[Writer] Style RAG unavailable; "
            f"using safe default presentation: {error}"
        )
        return []

    if not isinstance(results, list):
        print(
            "[Writer] Unexpected RAG result format; "
            "using safe default presentation."
        )
        return []

    profiles = []
    for item in results:
        if not isinstance(item, dict):
            continue

        metadata = item.get("metadata")
        if not isinstance(metadata, dict):
            metadata = {}

        description = item.get("description", "")
        if not isinstance(description, str):
            description = ""

        profiles.append({
            "profile_id": str(item.get("profile_id", "")),
            "description": description.strip(),
            "metadata": metadata,
            "distance": item.get("distance"),
        })

    print(f"[Writer] Retrieved {len(profiles)} style guideline(s) from ChromaDB.")
    for index, profile in enumerate(profiles, start=1):
        print(f"\n--- STYLE PROFILE {index} ---")
        print("Description:", profile["description"])
        print("Metadata:", profile["metadata"])
        print("Distance:", profile["distance"])

    return profiles[:3]


def _majority_choice(values, allowed_values, default):
    """Choisit la valeur autorisée la plus fréquente ; garde la valeur par défaut en cas d'égalité."""
    counts = {value: 0 for value in allowed_values}
    for value in values:
        if value in counts:
            counts[value] += 1

    highest = max(counts.values(), default=0)
    if highest == 0:
        return default

    winners = [value for value, count in counts.items() if count == highest]
    if default in winners:
        return default
    return winners[0]


def derive_presentation(
    style_profiles: list[dict],
    tool_results: dict,
) -> dict:
    """
    Convertit les métadonnées des profils RAG en une petite configuration de présentation validée.

    La chronologie est forcée à 'no_clear_timeline', car le dataset patient actuel
    ne fournit pas de chronologie clinique datée complète.
    """
    metadata_list = [
        profile.get("metadata", {})
        for profile in style_profiles
        if isinstance(profile, dict) and isinstance(profile.get("metadata"), dict)
    ]

    detail_level = _majority_choice(
        [meta.get("detail_level") for meta in metadata_list],
        {"concise", "moderate", "detailed"},
        "detailed",
    )
    organization = _majority_choice(
        [meta.get("organization") for meta in metadata_list],
        {"section_based", "paragraph_based"},
        "section_based",
    )
    structure = _majority_choice(
        [meta.get("structure") for meta in metadata_list],
        {"mixed", "presentation_then_course"},
        "mixed",
    )

    # Ne pas déduire de chronologie à partir de l'ordre des colonnes ou des sections du dataset.
    chronology = "no_clear_timeline"

    presentation = {
        "detail_level": detail_level,
        "organization": organization,
        "structure": structure,
        "chronology": chronology,
    }

    # Validation selon le même schéma que celui utilisé par l'exportateur PDF.
    return ReportPresentation.model_validate(presentation).model_dump()


def get_style_guidelines() -> list[str]:
    """Fonction de compatibilité pour le code existant qui attend des consignes textuelles."""
    return [
        profile["description"]
        for profile in get_style_profiles()
        if profile.get("description")
    ]


# ============================================================
# 5A. MATRICE D'AUDIT PAR CHAMP
# ============================================================

CLINICAL_FIELD_LABELS = {
    "PatientID": "Identifiant patient",
    "Sex": "Sexe",
    "AgeCategory": "Catégorie d'âge",
    "GeneralHealth": "État de santé général déclaré",
    "HeightInMeters": "Taille (m)",
    "WeightInKilograms": "Poids (kg)",
    "BMI": "IMC enregistré (kg/m²)",
    **CONDITION_LABELS,
    **DESCRIPTIVE_FIELDS,
}

CONDITION_CATEGORY_BY_FIELD = {
    field: category
    for category, fields in {
        "cardiovascular": ["HadHeartAttack", "HadAngina", "HadStroke"],
        "other_conditions": ["HadAsthma", "HadSkinCancer", "HadCOPD", "HadDepressiveDisorder", "HadKidneyDisease", "HadArthritis", "HadDiabetes"],
        "functional_difficulties": ["DifficultyWalking", "DifficultyDressingBathing", "DifficultyErrands", "DifficultyConcentrating", "DeafOrHardOfHearing", "BlindOrVisionDifficulty"],
    }.items()
    for field in fields
}

CLINICAL_COLUMNS = [
    "PatientID", "Sex", "AgeCategory", "GeneralHealth",
    "HeightInMeters", "WeightInKilograms", "BMI",
    "HadHeartAttack", "HadAngina", "HadStroke", "HadAsthma",
    "HadSkinCancer", "HadCOPD", "HadDepressiveDisorder",
    "HadKidneyDisease", "HadArthritis", "HadDiabetes",
    "DifficultyWalking", "DifficultyDressingBathing",
    "DifficultyErrands", "DifficultyConcentrating",
    "DeafOrHardOfHearing", "BlindOrVisionDifficulty",
    "SmokerStatus", "ECigaretteUsage", "AlcoholDrinkers",
]


def _french_field_status(status, field):
    if status == "reported_yes":
        return "Réponse positive déclarée" if field not in FUNCTIONAL_FIELDS else "Difficulté rapportée"
    if status == "reported_no":
        return "Réponse négative déclarée" if field not in FUNCTIONAL_FIELDS else "Aucune difficulté rapportée"
    if status == "column_not_available":
        return "Colonne absente de la table source"
    if status == "unknown_or_missing":
        return "Valeur manquante ou non interprétable"
    if status == "reported_value":
        return "Valeur renseignée"
    return "Statut non déterminé"


def build_field_audit_matrix(tool_results: dict) -> list[dict]:
    """Une ligne d'audit par colonne clinique conservée ; ne jamais déduire les valeurs manquantes."""
    patient = resolve_value(tool_results, "patient_lookup.patient") or {}
    analysis = resolve_value(tool_results, "data_analysis.analysis") or {}
    general = analysis.get("general_information") or {}
    conditions = analysis.get("reported_conditions") or {}
    bmi = analysis.get("bmi_analysis") or {}
    source_columns = analysis.get("source_columns") or {}
    matrix = []

    for field in CLINICAL_COLUMNS:
        raw = patient.get(field)
        source_tool = "patient_lookup"
        source_path = f"patient_lookup.patient.{field}"
        interpretation = "reported_value" if raw is not None else "unknown_or_missing"

        if field in CONDITION_CATEGORY_BY_FIELD:
            category = CONDITION_CATEGORY_BY_FIELD[field]
            field_info = (conditions.get(category) or {}).get("fields", {}).get(field, {})
            raw = field_info.get("raw_value", raw)
            interpretation = field_info.get("interpretation", "unknown_or_missing")
            source_tool = "data_analysis"
            source_path = f"data_analysis.analysis.reported_conditions.{category}.fields.{field}.interpretation"
            column_available = field_info.get("column_available", raw is not None)
        elif field in ("AgeCategory", "Sex", "GeneralHealth"):
            key = {"AgeCategory": "age_category", "Sex": "sex", "GeneralHealth": "general_health"}[field]
            info = (general.get("fields") or {}).get(field, {})
            raw = info.get("raw_value", general.get(key, raw))
            interpretation = info.get("interpretation", "reported_value" if raw is not None else "unknown_or_missing")
            source_tool = "data_analysis"
            source_path = f"data_analysis.analysis.general_information.fields.{field}.interpretation"
            column_available = info.get("column_available", raw is not None)
        elif field in ("HeightInMeters", "WeightInKilograms", "BMI"):
            key = {"HeightInMeters": "height_m", "WeightInKilograms": "weight_kg", "BMI": "recorded_bmi"}[field]
            raw = patient.get(field)
            interpretation = "reported_value" if raw is not None else "unknown_or_missing"
            column_available = source_columns.get(field, {}).get("column_available", raw is not None)
            # La source brute reste la référence ; l'IMC calculé est représenté séparément dans les affirmations.
        else:
            column_available = source_columns.get(field, {}).get("column_available", raw is not None)
            interpretation = "reported_value" if raw is not None else "unknown_or_missing"

        if not column_available:
            interpretation = "column_not_available"
        matrix.append({
            "field": field,
            "label": CLINICAL_FIELD_LABELS.get(field, field),
            "raw_value": raw,
            "interpretation": interpretation,
            "interpretation_label": _french_field_status(interpretation, field),
            "source_tool": source_tool,
            "source_path": source_path,
            "source_tools": (
                ["patient_lookup", "data_analysis"]
                if (field in CONDITION_CATEGORY_BY_FIELD or field in ("AgeCategory", "Sex", "GeneralHealth")) and field in patient
                else [source_tool]
            ),
            "source_fields": (
                [f"patient_lookup.patient.{field}", source_path]
                if (field in CONDITION_CATEGORY_BY_FIELD or field in ("AgeCategory", "Sex", "GeneralHealth")) and field in patient
                else [source_path]
            ),
            "included_in_report": True,
        })
    return matrix


def build_audit_summary(matrix: list[dict]) -> dict:
    """Compteurs de couverture compacts, dérivés exclusivement de la matrice d'audit."""
    total = len(matrix)
    reported = sum(row.get("interpretation") == "reported_value" for row in matrix)
    positive = sum(row.get("interpretation") == "reported_yes" for row in matrix)
    negative = sum(row.get("interpretation") == "reported_no" for row in matrix)
    missing = sum(row.get("interpretation") == "unknown_or_missing" for row in matrix)
    unavailable = sum(row.get("interpretation") == "column_not_available" for row in matrix)
    return {
        "total_fields": total,
        "reported_values": reported,
        "positive_responses": positive,
        "negative_responses": negative,
        "unknown_or_missing": missing,
        "columns_not_available": unavailable,
    }


# ============================================================
# 5. GÉNÉRATION DÉTERMINISTE DES AFFIRMATIONS
# ============================================================



def _synthetic_records(tool_result: dict, collection_key: str) -> list[dict]:
    """Renvoie uniquement les enregistrements de démo explicitement marqués synthétiques ; ne jamais les traiter comme réels."""
    if not isinstance(tool_result, dict):
        return []
    synthetic_data = tool_result.get("synthetic_data")
    if not isinstance(synthetic_data, dict):
        return []
    records = synthetic_data.get(collection_key) or []
    if not isinstance(records, list):
        return []
    if synthetic_data.get("source") != "synthetic_demo" or synthetic_data.get("is_synthetic") is not True or synthetic_data.get("not_for_clinical_use") is not True:
        return []
    return [row for row in records if isinstance(row, dict) and row.get("source") == "synthetic_demo" and row.get("is_synthetic") in (1, True) and row.get("not_for_clinical_use") in (1, True)]


def _format_synthetic_lab_section(tool_results: dict) -> tuple[str, bool]:
    result = tool_results.get("get_lab_results") or {}
    rows = _synthetic_records(result, "lab_results")
    real_data = result.get("real_data") if isinstance(result, dict) else None
    lines = ["DONNÉES DE DÉMONSTRATION — RÉSULTATS ENTIÈREMENT FICTIFS."]
    lines.append("Aucune mesure biologique réelle n'est disponible dans le dataset source.")
    if not rows:
        lines.append("Aucun scénario biologique synthétique n'a été généré pour ce patient.")
        lines.append("Aucune valeur fictive n'est présentée : aucune mesure n'a été réalisée chez le patient et aucune donnée de démonstration n'est utilisable cliniquement.")
        return "\n".join(lines), False
    for row in rows:
        name = row.get("display_name") or row.get("analyte") or "Paramètre"
        value = row.get("value")
        unit = row.get("unit") or ""
        date = row.get("simulated_date") or "date non renseignée"
        lines.append(f"{name} : {value} {unit} (date simulée : {date}).")
    lines.append("Ces valeurs sont générées artificiellement pour illustrer le fonctionnement de MedAssist. Elles n'ont pas été mesurées chez le patient, ne constituent pas des résultats biologiques et sont non utilisables cliniquement et ne doivent faire l'objet d'aucune interprétation ou décision clinique.")
    return "\n".join(lines), True


def _format_synthetic_medication_section(tool_results: dict) -> tuple[str, bool]:
    result = tool_results.get("get_medications") or {}
    rows = _synthetic_records(result, "medications")
    lines = ["DONNÉES DE DÉMONSTRATION — EXEMPLES FICTIFS, PAS DES PRESCRIPTIONS."]
    lines.append("Le dataset source ne contient aucune donnée sur les traitements réellement pris ou prescrits au patient ; son traitement réel reste inconnu.")
    if not rows:
        lines.append("Aucun exemple de classe médicamenteuse synthétique n'a été généré pour ce scénario.")
        return "\n".join(lines), False
    for row in rows:
        medication_class = row.get("medication_class") or "Classe non précisée"
        note = row.get("demonstration_note") or "Exemple fictif associé à une réponse déclarée."
        lines.append(f"{medication_class} — {note}")
    lines.append("Ces classes sont des exemples fictifs associés à des conditions rapportées. Elles ne prouvent pas qu'un traitement existe, n'indiquent aucune prescription réelle et ne constituent ni une recommandation ni une proposition thérapeutique. Les conditions sont autodéclarées et ne sont pas des diagnostics confirmés.")
    return "\n".join(lines), True


def build_claims(tool_results: dict) -> list[dict]:
    """Construit des affirmations traçables, y compris les valeurs manquantes."""
    claims = []

    def add_claim(text: str, tool: str, field: str):
        claims.append({
            "text": text,
            "source_tools": [tool],
            "source_fields": [field],
        })

    patient = resolve_value(tool_results, "patient_lookup.patient") or {}
    patient_id = patient.get("PatientID")
    if patient_id is not None:
        add_claim(f"Identifiant du patient : {patient_id}.", "patient_lookup", "patient_lookup.patient.PatientID")

    analysis = resolve_value(tool_results, "data_analysis.analysis") or {}
    general = analysis.get("general_information") or {}
    general_fields = {
        "age_category": ("catégorie d'âge", "AgeCategory"),
        "sex": ("sexe", "Sex"),
        "general_health": ("état de santé général déclaré", "GeneralHealth"),
    }
    for key, (label, source_field) in general_fields.items():
        value = general.get(key)
        if value is not None:
            claims.append({
                "text": f"Valeur déclarée pour {label} : {format_source_value(source_field, value)}.",
                "source_tools": ["patient_lookup", "data_analysis"],
                "source_fields": [
                    f"patient_lookup.patient.{source_field}",
                    f"data_analysis.analysis.general_information.{key}",
                ],
            })

    bmi = analysis.get("bmi_analysis") or {}
    bmi_claims = {
        "height_m": ("Taille", " m"),
        "weight_kg": ("Poids", " kg"),
        "recorded_bmi": ("IMC enregistré dans le dataset", " kg/m²"),
        "calculated_bmi": ("IMC recalculé à partir de la taille et du poids", " kg/m²"),
        "difference": ("Écart entre IMC recalculé et IMC enregistré", " kg/m²"),
        "status": ("Statut de l'analyse anthropométrique", ""),
    }
    for key, (label, unit) in bmi_claims.items():
        value = bmi.get(key)
        if value is not None:
            if key in ("height_m", "weight_kg", "recorded_bmi"):
                raw_field = {"height_m": "HeightInMeters", "weight_kg": "WeightInKilograms", "recorded_bmi": "BMI"}[key]
                claims.append({
                    "text": f"{label} : {value}{unit}.",
                    "source_tools": ["patient_lookup", "data_analysis"],
                    "source_fields": [
                        f"patient_lookup.patient.{raw_field}",
                        f"data_analysis.analysis.bmi_analysis.{key}",
                    ],
                })
            else:
                add_claim(
                    f"{label} : {value}{unit}.",
                    "data_analysis",
                    f"data_analysis.analysis.bmi_analysis.{key}",
                )

    conditions = analysis.get("reported_conditions") or {}
    for category, category_data in conditions.items():
        if not isinstance(category_data, dict):
            continue
        field_details = category_data.get("fields") or {}
        for condition, detail in field_details.items():
            if not isinstance(detail, dict):
                continue
            status = detail.get("interpretation", "unknown_or_missing")
            label = CONDITION_LABELS.get(condition, condition)
            if status in ("reported_yes", "reported_no"):
                claim_text = condition_statement(label, status == "reported_yes", condition)
            elif status == "column_not_available":
                claim_text = f"{label} : colonne absente de la table source ; statut non évaluable."
            else:
                claim_text = f"{label} : réponse inconnue ou non renseignée ; aucune conclusion positive ou négative n'est tirée."
            interpretation_path = f"data_analysis.analysis.reported_conditions.{category}.fields.{condition}.interpretation"
            if condition in patient:
                claim_tools = ["patient_lookup", "data_analysis"]
                claim_fields = [f"patient_lookup.patient.{condition}", interpretation_path]
            else:
                claim_tools = ["data_analysis"]
                claim_fields = [interpretation_path]
            claims.append({
                "text": claim_text,
                "source_tools": claim_tools,
                "source_fields": claim_fields,
            })
        for count_key in ("positive_count", "negative_count", "unknown_count"):
            count = category_data.get(count_key)
            if count is not None:
                count_label = {
                    "positive_count": "réponses positives",
                    "negative_count": "réponses négatives",
                    "unknown_count": "réponses inconnues ou manquantes",
                }[count_key]
                add_claim(
                    f"Catégorie {category} : {count} {count_label}.",
                    "data_analysis",
                    f"data_analysis.analysis.reported_conditions.{category}.{count_key}",
                )

    for field, label in DESCRIPTIVE_FIELDS.items():
        value = patient.get(field)
        if value is not None:
            add_claim(
                f"{label} : {format_source_value(field, value)}.",
                "patient_lookup",
                f"patient_lookup.patient.{field}",
            )

    # Affirmations champ par champ pour les informations générales, valeurs manquantes comprises.
    general_detail = general.get("fields") or {}
    for field, info in general_detail.items():
        if not isinstance(info, dict):
            continue
        interpretation = info.get("interpretation", "unknown_or_missing")
        if interpretation != "reported_value":
            label = CLINICAL_FIELD_LABELS.get(field, field)
            text = (
                f"{label} : colonne absente de la table source."
                if interpretation == "column_not_available"
                else f"{label} : valeur non renseignée."
            )
            interpretation_path = f"data_analysis.analysis.general_information.fields.{field}.interpretation"
            if field in patient:
                claim_tools = ["patient_lookup", "data_analysis"]
                claim_fields = [f"patient_lookup.patient.{field}", interpretation_path]
            else:
                claim_tools = ["data_analysis"]
                claim_fields = [interpretation_path]
            claims.append({
                "text": text,
                "source_tools": claim_tools,
                "source_fields": claim_fields,
            })

    validation = tool_results.get("validate_data") or {}
    if isinstance(validation, dict):
        for key in ("validation_status", "total_issues"):
            value = validation.get(key)
            if value is not None:
                add_claim(
                    f"Validation des données — {key} : {value}.",
                    "validate_data",
                    f"validate_data.{key}",
                )
    # Les valeurs de démo synthétiques sont des affirmations séparées avec des chemins de provenance explicites.
    lab_result = tool_results.get("get_lab_results") or {}
    for index, row in enumerate(_synthetic_records(lab_result, "lab_results")):
        label = row.get("display_name") or row.get("analyte") or "Paramètre"
        add_claim(
            f"Valeur simulée de démonstration — {label} : {row.get('value')} {row.get('unit') or ''} (non mesurée, non clinique).",
            "get_lab_results",
            f"get_lab_results.synthetic_data.lab_results.{index}.value",
        )
        add_claim(
            f"Provenance de démonstration — {label} : source synthetic_demo, non utilisable cliniquement.",
            "get_lab_results",
            f"get_lab_results.synthetic_data.lab_results.{index}.source",
        )

    medication_result = tool_results.get("get_medications") or {}
    for index, row in enumerate(_synthetic_records(medication_result, "medications")):
        add_claim(
            f"Exemple fictif de classe médicamenteuse : {row.get('medication_class')}; il ne s'agit pas d'une prescription.",
            "get_medications",
            f"get_medications.synthetic_data.medications.{index}.medication_class",
        )
        add_claim(
            "Provenance de démonstration du médicament : source synthetic_demo, non utilisable cliniquement.",
            "get_medications",
            f"get_medications.synthetic_data.medications.{index}.source",
        )

    return claims


def build_clinical_summary(patient_id: str, tool_results: dict) -> str:
    """Synthèse détaillée et exhaustive des informations effectivement disponibles."""
    patient = resolve_value(tool_results, "patient_lookup.patient") or {}
    analysis = resolve_value(tool_results, "data_analysis.analysis") or {}
    general = analysis.get("general_information") or {}
    bmi = analysis.get("bmi_analysis") or {}
    conditions = analysis.get("reported_conditions") or {}
    paragraphs: list[str] = []

    # 1. Profil sociodémographique et perception déclarée de la santé.
    profile = []
    age = general.get("age_category")
    sex = general.get("sex")
    health = general.get("general_health")
    if age is not None:
        profile.append(f"une tranche d'âge de **{format_source_value('AgeCategory', age)}**")
    if sex is not None:
        profile.append(f"un sexe renseigné comme **{format_source_value('Sex', sex)}**")
    if profile:
        paragraphs.append("Le dossier concerne une personne présentant " + " et ".join(profile) + ".")
    else:
        paragraphs.append("Les informations démographiques ne sont pas renseignées dans les données transmises.")
    if health is not None:
        health_value = format_source_value("GeneralHealth", health)
        paragraphs.append(
            f"Sur le plan de la perception subjective de sa santé, la personne interrogée la qualifie de **{str(health_value).lower()}**. "
            "Cette appréciation correspond à une réponse déclarative et doit être distinguée d'une évaluation clinique ou d'un examen objectif."
        )
    else:
        paragraphs.append("La variable relative à l'état de santé général n'est pas renseignée.")

    # 2. Conditions : restituer les réponses positives, négatives et inconnues.
    category_labels = {
        "cardiovascular": "antécédents cardiovasculaires évalués",
        "other_conditions": "autres conditions de santé évaluées",
        "functional_difficulties": "limitations fonctionnelles et sensorielles évaluées",
    }
    positive_conditions, negative_conditions, missing_conditions = [], [], []
    positive_functional, negative_functional, missing_functional = [], [], []
    category_summaries = []
    for category, data in conditions.items():
        if not isinstance(data, dict):
            continue
        yes_fields = data.get("reported_yes") or []
        no_fields = data.get("reported_no") or []
        missing_fields = data.get("unknown_or_missing") or []
        if not isinstance(yes_fields, list): yes_fields = []
        if not isinstance(no_fields, list): no_fields = []
        if not isinstance(missing_fields, list): missing_fields = []
        label = category_labels.get(category, category.replace("_", " "))
        # Privilégie les comptes exacts des listes de champs ; n'utilise les compteurs qu'en dernier recours.
        pos_n = data.get("positive_count", len(yes_fields))
        neg_n = data.get("negative_count", len(no_fields))
        miss_n = data.get("unknown_count", len(missing_fields))
        category_summaries.append(
            f"{label} : **{pos_n} réponse(s) positive(s)**, **{neg_n} réponse(s) négative(s)** et **{miss_n} réponse(s) inconnue(s) ou manquante(s)**"
        )
        for field in yes_fields:
            target = positive_functional if field in FUNCTIONAL_FIELDS else positive_conditions
            target.append(CONDITION_LABELS.get(field, field))
        for field in no_fields:
            target = negative_functional if field in FUNCTIONAL_FIELDS else negative_conditions
            target.append(CONDITION_LABELS.get(field, field))
        for field in missing_fields:
            target = missing_functional if field in FUNCTIONAL_FIELDS else missing_conditions
            target.append(CONDITION_LABELS.get(field, field))

    if positive_conditions:
        paragraphs.append(
            "Parmi les antécédents ou conditions de santé explorés, les réponses positives concernent **"
            + ", ".join(positive_conditions)
            + "**. Il s'agit de conditions rapportées dans le jeu de données ; les réponses ne précisent ni la date d'apparition, ni la sévérité, ni le statut actuel, ni les éventuels traitements. Elles ne constituent pas une confirmation diagnostique indépendante."
        )
    else:
        paragraphs.append("Aucune réponse positive n'est recensée parmi les conditions de santé exploitables. Cela ne signifie pas que toutes les conditions possibles ont été exclues : seules les variables présentes dans le jeu de données ont été examinées.")
    if negative_conditions:
        paragraphs.append(
            "Les réponses négatives portent sur **" + ", ".join(negative_conditions)
            + "**. Elles correspondent aux réponses enregistrées pour ces variables, et non à une exclusion médicale vérifiée."
        )
    if missing_conditions:
        paragraphs.append(
            "Pour les conditions suivantes, aucune réponse binaire exploitable n'est disponible : **"
            + ", ".join(missing_conditions)
            + "**. Ces éléments doivent donc être considérés comme inconnus ou non renseignés, et non comme négatifs."
        )
    if category_summaries:
        paragraphs.append("Le niveau de renseignement des variables explorées est détaillé ci-dessous : " + "; ".join(category_summaries) + ". Les effectifs décrivent uniquement les champs prévus par l'analyse et ne constituent pas une mesure de gravité ou de risque.")

    # 3. Autonomie / fonctionnel / sensoriel.
    if positive_functional:
        paragraphs.append(
            "Sur le plan fonctionnel et sensoriel, les réponses positives signalent **"
            + ", ".join(positive_functional)
            + "**. Le jeu de données ne précise pas le degré de difficulté, sa fréquence, son ancienneté, les aides utilisées ni ses conséquences concrètes sur les activités quotidiennes."
        )
    if negative_functional:
        paragraphs.append(
            "Aucune difficulté n'est rapportée dans les domaines suivants : "
            + ", ".join(negative_functional)
            + ". Cette absence de difficulté rapportée est limitée aux items interrogés et ne vaut pas évaluation globale de l'autonomie."
        )
    if missing_functional:
        paragraphs.append(
            "Les items fonctionnels ou sensoriels suivants ne disposent pas de réponse exploitable : **"
            + ", ".join(missing_functional)
            + "**. Leur statut reste donc indéterminé."
        )

    # 4. Mesures : exploiter IMC source, IMC recalculé, écart et statut.
    height, weight = bmi.get("height_m"), bmi.get("weight_kg")
    recorded_bmi = bmi.get("recorded_bmi")
    calculated_bmi = bmi.get("calculated_bmi")
    bmi_status = bmi.get("status")
    anthropometric = []
    if height is not None: anthropometric.append(f"taille : **{height} m**")
    if weight is not None: anthropometric.append(f"poids : **{weight} kg**")
    if recorded_bmi is not None: anthropometric.append(f"IMC enregistré dans la source : **{recorded_bmi} kg/m²**")
    if calculated_bmi is not None: anthropometric.append(f"IMC recalculé à partir du poids et de la taille : **{calculated_bmi} kg/m²**")
    if anthropometric:
        paragraphs.append("Les mesures anthropométriques disponibles sont : " + "; ".join(anthropometric) + ".")
    if bmi.get("difference") is not None:
        paragraphs.append(
            f"L'écart calculé entre l'IMC recalculé et l'IMC enregistré est de **{bmi['difference']} kg/m²** (calcul effectué comme IMC recalculé moins IMC enregistré). Cette valeur est restituée à titre de contrôle de cohérence des données, sans conclusion clinique."
        )
    if bmi_status is not None:
        status_text = {
            "calculated": "le calcul de l'IMC a pu être effectué",
            "not_available": "les mesures nécessaires au calcul de l'IMC ne sont pas toutes disponibles",
            "invalid_measurements": "les mesures disponibles ne permettent pas un calcul valide de l'IMC",
        }.get(bmi_status, f"le statut retourné par l'analyse est « {bmi_status} »")
        paragraphs.append("Concernant le traitement des mesures, " + status_text + ".")
    if not anthropometric and bmi_status is None:
        paragraphs.append("Aucune mesure anthropométrique exploitable n'est disponible.")

    # 5. Habitudes de vie : ne pas interpréter le code alcool non documenté.
    lifestyle = []
    smoker = patient.get("SmokerStatus")
    ecigarette = patient.get("ECigaretteUsage")
    alcohol = patient.get("AlcoholDrinkers")
    if smoker is not None:
        lifestyle.append(f"statut tabagique : **{format_source_value('SmokerStatus', smoker)}**")
    if ecigarette is not None:
        lifestyle.append(f"utilisation de cigarette électronique : **{format_source_value('ECigaretteUsage', ecigarette)}**")
    if alcohol is not None:
        lifestyle.append(f"variable AlcoholDrinkers : valeur brute **{alcohol}**")
    if lifestyle:
        paragraphs.append("Les données relatives aux habitudes de vie indiquent " + "; ".join(lifestyle) + ". La valeur de la variable AlcoholDrinkers est conservée sous sa forme brute, car son codage n'a pas été validé ; aucune conclusion sur la consommation d'alcool n'en est tirée.")
    for field, label in DESCRIPTIVE_FIELDS.items():
        if patient.get(field) is None:
            paragraphs.append(f"La variable « {label} » n'est pas renseignée.")

    # 6. Contrôle qualité : intégrer seulement les sorties effectivement fournies.
    validation = tool_results.get("validate_data") or {}
    if isinstance(validation, dict) and validation:
        val_status = validation.get("validation_status")
        total_issues = validation.get("total_issues")
        quality_parts = []
        if val_status is not None: quality_parts.append(f"statut de validation : **{val_status}**")
        if total_issues is not None: quality_parts.append(f"nombre de problèmes détectés : **{total_issues}**")
        if quality_parts:
            paragraphs.append("Le contrôle de qualité des données a retourné " + " ; ".join(quality_parts) + ". Ces indicateurs décrivent les contrôles automatisés effectués, et ne constituent pas une validation médicale du dossier.")

    # 7. Disponibilité des autres domaines cliniques.
    unavailable_domains = []
    for tool_name, domain in (
        ("get_history", "historique médical détaillé"),
        ("get_lab_results", "résultats biologiques détaillés"),
        ("get_medications", "prescriptions médicamenteuses"),
    ):
        result = tool_results.get(tool_name)
        if not isinstance(result, dict):
            unavailable_domains.append(domain)
            continue
        status = result.get("status")
        if tool_name == "get_lab_results":
            if not _synthetic_records(result, "lab_results"):
                unavailable_domains.append(domain + " réels")
        elif tool_name == "get_medications":
            if not _synthetic_records(result, "medications"):
                unavailable_domains.append(domain + " réelles")
        elif status != "success":
            unavailable_domains.append(domain)
    if unavailable_domains:
        paragraphs.append(
            "Les sources actuellement consultées ne fournissent pas de données réelles exploitables pour : **"
            + ", ".join(unavailable_domains)
            + "**. Les exemples synthétiques éventuels sont présentés séparément et ne remplacent pas les informations absentes."
        )
    else:
        paragraphs.append("Les informations retournées par les outils sont décrites dans les sections dédiées, en distinguant strictement les données source des exemples synthétiques.")

    synthetic_labs = _synthetic_records(tool_results.get("get_lab_results") or {}, "lab_results")
    if synthetic_labs:
        paragraphs.append("Des valeurs biologiques fictives de démonstration sont affichées. Elles ne sont ni mesurées chez le patient ni utilisables pour une interprétation ou une décision clinique.")
    synthetic_meds = _synthetic_records(tool_results.get("get_medications") or {}, "medications")
    if synthetic_meds:
        paragraphs.append("Des classes médicamenteuses fictives sont affichées à titre d'exemple uniquement. Le traitement réel du patient demeure inconnu et aucune prescription n'est documentée.")

    # 8. Synthèse des limites et prudence d'interprétation.
    paragraphs.append(
        "En résumé, cette synthèse rassemble les réponses déclaratives, les mesures anthropométriques, les variables d'habitudes de vie et les contrôles de qualité effectivement disponibles pour ce patient. Le jeu de données ne documente pas systématiquement la temporalité, la sévérité, l'évolution, les traitements ou la confirmation médicale des conditions rapportées. Toute donnée absente, inconnue ou non exploitable est conservée comme telle et n'est jamais assimilée à une réponse négative. Le document constitue une aide à la lecture des données et ne remplace pas le dossier médical complet ni l'évaluation du professionnel de santé."
    )
    return "\n\n".join(paragraphs)


# ============================================================
# 6. SECTIONS DÉTERMINISTES DU RAPPORT
# ============================================================

def build_deterministic_sections(
    patient_id: str,
    tool_results: dict,
) -> list[dict]:
    """Construit les sections du rapport à partir des seules données sources."""
    patient = resolve_value(tool_results, "patient_lookup.patient") or {}
    analysis = resolve_value(tool_results, "data_analysis.analysis") or {}

    general = analysis.get("general_information") or {}
    bmi = analysis.get("bmi_analysis") or {}
    conditions = analysis.get("reported_conditions") or {}

    identification_lines = [f"Identifiant du patient : {patient_id}."]

    general_lines = []
    for field, label in (
        ("age_category", "Catégorie d'âge"),
        ("sex", "Sexe"),
        ("general_health", "État de santé général déclaré"),
    ):
        value = general.get(field)
        if value is not None:
            source_field = {"age_category": "AgeCategory", "sex": "Sex", "general_health": "GeneralHealth"}[field]
            general_lines.append(
                f"{label} : {format_source_value(source_field, value)}."
            )

    condition_lines = []
    for category_data in conditions.values():
        if not isinstance(category_data, dict):
            continue
        for field in category_data.get("reported_yes", []) or []:
            label = CONDITION_LABELS.get(field, field)
            condition_lines.append(condition_statement(label, True, field))
        for field in category_data.get("reported_no", []) or []:
            label = CONDITION_LABELS.get(field, field)
            condition_lines.append(condition_statement(label, False, field))

    if not condition_lines:
        condition_lines = [
            "Aucune information sur les conditions de santé n'est disponible dans l'analyse retournée."
        ]

    descriptive_lines = []
    for field, label in DESCRIPTIVE_FIELDS.items():
        value = patient.get(field)
        if value is not None:
            descriptive_lines.append(
                f"{label} : {format_source_value(field, value)}."
            )

    for field, label, unit in (
        ("height_m", "Taille", " m"),
        ("weight_kg", "Poids", " kg"),
        ("recorded_bmi", "IMC enregistré dans la source", " kg/m²"),
        ("calculated_bmi", "IMC recalculé", " kg/m²"),
        ("difference", "Écart entre IMC recalculé et enregistré", " kg/m²"),
    ):
        value = bmi.get(field)
        if value is not None:
            descriptive_lines.append(f"{label} : {value}{unit}.")

    if not descriptive_lines:
        descriptive_lines = ["Aucun indicateur descriptif n'est disponible."]

    limitations = [
        "Les conditions de santé correspondent aux réponses rapportées dans le dataset et ne sont pas des diagnostics médicaux indépendamment confirmés.",
        "Le dataset ne documente pas systématiquement la date d'apparition, la sévérité, l'évolution ou le traitement des conditions rapportées.",
        "Le dataset source ne contient pas de mesures biologiques détaillées ; toute valeur affichée comme synthetic_demo est fictive, non mesurée chez le patient et non utilisable cliniquement.",
        "Le dataset source ne contient pas de prescriptions médicamenteuses ; les classes synthetic_demo sont des exemples fictifs et ne décrivent pas le traitement réel du patient.",
        "Le dataset ne fournit pas d'historique hospitalier chronologique complet.",
        "Une information manquante ou inconnue n'est jamais interprétée comme une réponse négative.",
    ]

    validation = tool_results.get("validate_data") or {}
    if validation.get("validation_status") is not None:
        limitations.append(
            f"Statut de validation des données : {validation['validation_status']}."
        )
    if validation.get("total_issues") is not None:
        limitations.append(
            f"Nombre de problèmes de qualité détectés : {validation['total_issues']}."
        )

    summary = build_clinical_summary(
        patient_id=str(patient_id),
        tool_results=tool_results,
    )

    # Évalue chaque section synthétique une seule fois pour que contenu et statut restent cohérents.
    lab_content, has_synthetic_labs = _format_synthetic_lab_section(tool_results)
    medication_content, has_synthetic_medications = (
        _format_synthetic_medication_section(tool_results)
    )

    return [
        {
            "title": "Identification du patient",
            "content": "\n".join(identification_lines),
            "status": "available",
        },
        {
            "title": "Informations générales",
            "content": "\n".join(general_lines) if general_lines else "Les informations générales ne sont pas disponibles.",
            "status": "available" if general_lines else "not_available",
        },
        {
            "title": "Conditions de santé rapportées",
            "content": "\n".join(condition_lines),
            "status": "available" if conditions else "not_available",
        },
        {
            "title": "Indicateurs descriptifs",
            "content": "\n".join(descriptive_lines),
            "status": "available" if descriptive_lines else "not_available",
        },
        {
            "title": "Résultats biologiques",
            "content": lab_content,
            "status": (
                "synthetic_demo_only"
                if has_synthetic_labs
                else "not_available"
            ),
        },
        {
            "title": "Médicaments",
            "content": medication_content,
            "status": (
                "synthetic_demo_only"
                if has_synthetic_medications
                else "not_available"
            ),
        },
        {
            "title": "Qualité des données et limites",
            "content": "\n".join(limitations),
            "status": "available",
        },
        {
            "title": "Synthèse générale",
            "content": summary,
            "status": "available",
        },
    ]


def normalize_sections(
    raw_report: dict,
    tool_results: dict,
) -> dict:
    """
    Remplace les sections générées par des sections déterministes dérivées de la source.
    Cela garantit les huit sections obligatoires et leur ordre.
    """
    patient = resolve_value(
        tool_results,
        "patient_lookup.patient",
    ) or {}

    patient_id = patient.get("PatientID")

    if patient_id is None:
        raise ValueError("Patient ID is missing from patient_lookup.")

    raw_report["sections"] = build_deterministic_sections(
        str(patient_id),
        tool_results,
    )

    return raw_report


# ============================================================
# 7. VALIDATION DES SOURCES DES AFFIRMATIONS
# ============================================================

def validate_claim_sources(report: WriterReport) -> WriterReport:
    for claim in report.claims:
        if len(claim.source_tools) != len(claim.source_fields):
            raise ValueError(
                "Each source tool must have one corresponding source field."
            )

        for tool, field in zip(
            claim.source_tools,
            claim.source_fields,
        ):
            if tool not in ALLOWED_SOURCE_TOOLS:
                raise ValueError(f"Disallowed source tool: {tool}")

            if not field.startswith(tool + "."):
                raise ValueError(
                    f"Source field '{field}' does not match tool '{tool}'."
                )

    return report


# ============================================================
# 8. AGENT WRITER
# ============================================================

def writer(
    patient_id: str,
    objective: str,
    tool_results: dict,
    safety_notes: Optional[list[str]] = None,
) -> dict:
    """
    Génère le rapport structuré MedAssist.

    Choix de conception important :
    - ChromaDB n'est interrogé que pour le style de rédaction.
    - Les faits et le texte du rapport sont construits de façon déterministe.
    - Les affirmations sont reconstruites à partir des résultats des outils.
    - Aucune sortie libre du LLM n'est acceptée comme preuve patient.

    La signature de la fonction reste compatible avec graph.py.
    """
    try:
        patient_id = str(patient_id)

        validate_writer_input(
            patient_id=patient_id,
            objective=objective,
            tool_results=tool_results,
        )

        # Récupère les profils de style génériques et traduit leurs métadonnées en
        # réglages de présentation PDF autorisés. Les faits cliniques restent déterministes.
        style_profiles = get_style_profiles()
        presentation = derive_presentation(style_profiles, tool_results)

        print("[Writer] RAG-derived presentation:", presentation)

        audit_matrix = build_field_audit_matrix(tool_results)
        report = {
            "patient_id": patient_id,
            "title": "Synthèse des informations de santé",
            "sections": [],
            "claims": build_claims(tool_results),
            "audit_matrix": audit_matrix,
            "audit_summary": build_audit_summary(audit_matrix),
            "presentation": presentation,
            "limitations": [
                "Le dataset ne contient pas de mesures biologiques détaillées.",
                "Le dataset ne contient pas de prescriptions médicamenteuses.",
                "Le dataset ne fournit pas d'historique hospitalier chronologique complet.",
                "Les conditions rapportées ne constituent pas des diagnostics médicalement confirmés.",
            ],
            "disclaimer": (
                "Ce document constitue une synthèse informative fondée sur "
                "les données disponibles. Il ne constitue ni un diagnostic "
                "médical ni une recommandation thérapeutique."
            ),
        }

        normalize_sections(report, tool_results)

        validated_report = WriterReport.model_validate(report)
        validate_claim_sources(validated_report)

        # Impose le nombre et l'ordre exacts des sections après validation Pydantic.
        titles = [
            section.title
            for section in validated_report.sections
        ]

        if titles != REQUIRED_SECTIONS:
            raise ValueError(
                "Le rapport ne contient pas les huit sections obligatoires "
                "dans le bon ordre."
            )

        # Les exemples synthétiques ne doivent jamais être présentés comme de vraies données disponibles.
        sections_by_title = {
            section.title: section
            for section in validated_report.sections
        }
        protected_statuses = {
            "synthetic_demo_only",
            "not_available",
        }
        for title in ("Résultats biologiques", "Médicaments"):
            if sections_by_title[title].status not in protected_statuses:
                raise ValueError(
                    f"Statut non autorisé pour la section « {title} » : "
                    f"{sections_by_title[title].status}"
                )

        print("[Writer] Synthetic-data statuses validated.")
        print("[Writer] Medical summary successfully generated.")

        return {
            "status": "success",
            "message": "Synthèse médicale générée avec succès.",
            "report": validated_report.model_dump(),
            "style_guidelines_retrieved": len(style_profiles),
            "style_guidelines": [
                profile["description"]
                for profile in style_profiles
                if profile.get("description")
            ],
            "presentation": validated_report.presentation.model_dump(),
        }

    except Exception as error:
        print(f"[Writer] Error: {error}")

        return {
            "status": "error",
            "message": str(error),
            "report": None,
            "style_guidelines_retrieved": 0,
            "style_guidelines": [],
            "presentation": ReportPresentation().model_dump(),
        }


# ============================================================
# 9. TEST MANUEL
# ============================================================

if __name__ == "__main__":
    from src.tools.patient_lookup import patient_lookup
    from src.tools.get_history import get_history
    from src.tools.get_lab_results import get_lab_results
    from src.tools.get_medications import get_medications
    from src.tools.data_analysis import data_analysis
    from src.tools.validate_data import validate_data

    patient_id = 1

    print("\n========== WRITER TEST ==========")

    tool_results = {
        "patient_lookup": patient_lookup(patient_id),
        "get_history": get_history(patient_id),
        "get_lab_results": get_lab_results(patient_id),
        "get_medications": get_medications(patient_id),
        "data_analysis": data_analysis(patient_id),
        "validate_data": validate_data(patient_id),
    }

    result = writer(
        patient_id=str(patient_id),
        objective=(
            "Prepare a health information summary using the reported "
            "conditions and available descriptive indicators."
        ),
        tool_results=tool_results,
    )

    print("\n========== WRITER RESULT ==========")
    print(
        json.dumps(
            result,
            indent=4,
            ensure_ascii=False,
            default=str,
        )
    )

    if result.get("status") != "success":
        raise SystemExit(1)

    print("\nSection titles:")
    for section in result["report"]["sections"]:
        print("-", section["title"], "|", section["status"])

    print("\nClaims generated:", len(result["report"]["claims"]))


# ============================================================
# 10. RÉVISION ÉDITORIALE DEMANDÉE PAR LE MÉDECIN
# ============================================================

def _extract_json_object(raw: str) -> dict:
    """Extrait le premier objet JSON complet, en tolérant les balises et le préambule."""
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("Réponse vide du modèle.")

    cleaned = raw.strip()
    # Supprime les éventuels blocs de raisonnement du modèle et les balises Markdown.
    cleaned = re.sub(r"<think>.*?</think>", "", cleaned, flags=re.DOTALL | re.IGNORECASE).strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    decoder = json.JSONDecoder()
    for position, character in enumerate(cleaned):
        if character != "{":
            continue
        try:
            parsed, _ = decoder.raw_decode(cleaned[position:])
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed

    preview = cleaned[:700].replace("\n", " ")
    raise ValueError(
        "Le modèle n'a pas retourné un objet JSON complet et valide. "
        f"Début de la réponse reçue : {preview!r}"
    )



def _word_count(text: str) -> int:
    return len(re.findall(r"\b[\wÀ-ÿ'-]+\b", str(text or "")))


def _extractive_summary(source_text: str, minimum: int = 140, maximum: int = 180):
    """
    Construit un résumé plus court uniquement à partir de phrases complètes déjà présentes
    dans le résumé source fiable. Aucune nouvelle formulation ni aucun fait clinique n'est généré.
    """
    clean_source = re.sub(r"\*\*", "", str(source_text or ""))
    sentences = [
        part.strip()
        for part in re.split(
            r"(?<=[.!?])\s+(?=[A-ZÀ-ÖØ-Þ])",
            clean_source.replace("\n", " "),
        )
        if part.strip()
    ]
    if not sentences:
        return str(source_text or ""), _word_count(source_text), False

    # Ces phrases sources couvrent les principales conditions déclarées (positives/négatives),
    # la limitation fonctionnelle, les mesures disponibles et les limites
    # essentielles. Le détail des comptes reste volontairement dans les
    # sections détaillées/l'audit, et n'est pas compressé dans le résumé d'une demi-page.
    required_markers = (
        "réponses positives concernent",
        "il s'agit de conditions rapportées",
        "elles ne constituent pas une confirmation diagnostique",
        "les réponses négatives portent",
        "réponses positives signalent",
        "mesures anthropométriques disponibles",
        "sources actuellement consultées ne fournissent pas de données exploitables",
        "ne documente pas systématiquement la temporalité",
    )
    selected_indices = []
    for marker in required_markers:
        match_index = next(
            (i for i, sentence in enumerate(sentences)
             if marker in sentence.casefold()),
            None,
        )
        if match_index is not None and match_index not in selected_indices:
            selected_indices.append(match_index)

    count = sum(_word_count(sentences[i]) for i in selected_indices)

    # Complète l'espace restant avec des phrases sources utiles, sans couper
    # de phrase ni dépasser le maximum demandé.
    optional_markers = (
        "aucune difficulté n'est rapportée",
        "la valeur de la variable alcoholdrinkers",
        "statut tabagique",
        "une information absente",
        "ne remplace pas le dossier médical complet",
        "perception subjective de sa santé",
    )
    for marker in optional_markers:
        for index, sentence in enumerate(sentences):
            if marker in sentence.casefold() and index not in selected_indices:
                size = _word_count(sentence)
                if count + size <= maximum:
                    selected_indices.append(index)
                    count += size

    if count < minimum:
        ranked = sorted(
            enumerate(sentences),
            key=lambda pair: (
                -sum(term in pair[1].casefold() for term in (
                    "condition", "difficulté", "imc", "mesures",
                    "déclarative", "diagnostic", "biologique",
                    "traitement", "manquante", "inconnue",
                )),
                pair[0],
            ),
        )
        for index, sentence in ranked:
            if index in selected_indices:
                continue
            size = _word_count(sentence)
            if size and count + size <= maximum:
                selected_indices.append(index)
                count += size
            if count >= minimum:
                break

    if not minimum <= count <= maximum:
        return str(source_text or ""), _word_count(source_text), False

    selected_set = set(selected_indices)
    result = " ".join(
        sentence for index, sentence in enumerate(sentences)
        if index in selected_set
    )

    # Ne met en évidence que des expressions exactes du texte source.
    important_phrases = (
        "difficulté à marcher", "asthme", "cancer de la peau",
        "bronchopneumopathie chronique obstructive (BPCO)",
        "arthrite", "diabète", "IMC enregistré", "IMC recalculé",
        "données déclaratives",
    )
    for phrase in sorted(important_phrases, key=len, reverse=True):
        pattern = re.compile(re.escape(phrase), re.IGNORECASE)
        result = pattern.sub(lambda match: f"**{match.group(0)}**", result)

    return result, _word_count(result), True


def _presentation_request_options(feedback: str, presentation: dict) -> tuple[dict, bool, bool]:
    """Analyse les demandes explicites de mise en page et de résumé sans modifier les faits cliniques."""
    updated = dict(presentation or {})
    lower = str(feedback or "").casefold()

    paragraph_request = (
        bool(re.search(r"\b(tableau|tableaux)\b", lower))
        and bool(re.search(r"\b(paragraphe|paragraphes|texte|rédaction|rédigé|rédigés)\b", lower))
        and bool(re.search(
            r"remplac|convert|transform|pass|présent|mettre|format|sans|plutôt",
            lower,
        ))
    ) or any(term in lower for term in (
        "sans tableau", "sans tableaux", "pas de tableau", "pas de tableaux",
        "uniquement des paragraphes", "tout en paragraphes",
        "sous forme de paragraphes", "en texte continu",
    ))
    table_request = any(term in lower for term in (
        "crée des tableaux", "créer des tableaux", "ajoute des tableaux",
        "ajouter des tableaux", "sous forme de tableau", "sous forme de tableaux",
        "présente en tableau", "présenter en tableau",
    ))
    if paragraph_request:
        updated["use_tables"] = False
    elif table_request:
        updated["use_tables"] = True

    if any(term in lower for term in (
        "supprime l'annexe", "supprimer l'annexe", "sans annexe",
        "ne pas afficher l'annexe", "retire l'annexe", "retirer l'annexe",
    )):
        updated["show_audit_appendix"] = False
    elif any(term in lower for term in (
        "affiche l'annexe", "ajoute l'annexe", "réaffiche l'annexe",
        "remets l'annexe",
    )):
        updated["show_audit_appendix"] = True

    summary_request = any(term in lower for term in (
        "demi-page", "une demi page", "150 mots", "140 à 180 mots",
        "140-180 mots", "entre 140 et 180 mots", "environ 150 mots",
        "synthèse courte", "synthese courte", "raccourcis la synthèse",
        "raccourcir la synthèse", "plus concis", "plus concise",
        "rendre la synthèse plus concise", "raccourcir",
        "résumer davantage", "moins long", "plus court",
    ))
    if summary_request:
        updated["detail_level"] = "concise"
        updated["summary_target_words"] = 160
    elif any(term in lower for term in (
        "plus détaillé", "plus détaillée", "davantage de détails", "développer",
    )):
        updated["detail_level"] = "detailed"
        updated.pop("summary_target_words", None)

    has_layout_request = paragraph_request or table_request or any(
        term in lower for term in (
            "supprime l'annexe", "supprimer l'annexe", "sans annexe",
            "ne pas afficher l'annexe", "retire l'annexe", "retirer l'annexe",
            "affiche l'annexe", "ajoute l'annexe", "réaffiche l'annexe",
            "remets l'annexe",
        )
    )
    return updated, has_layout_request, summary_request


def revise_report_with_physician_feedback(
    report: dict,
    feedback: str,
    revision_number: int,
) -> dict:
    """
    Révision éditoriale progressive.
    - Conserve les huit sections et leurs statuts.
    - Garde une copie des sections initiales pour pouvoir enrichir une
      révision ultérieure même si une version précédente a été trop condensée.
    - Si le LLM omet une section, conserve son contenu précédent au lieu
      de faire échouer toute la révision.
    - Les claims, l'identité, les limites et la traçabilité restent verrouillés.
    """
    from src.llm import llm
    from langchain_core.messages import SystemMessage, HumanMessage

    if not isinstance(report, dict) or not isinstance(report.get("sections"), list):
        raise ValueError("Rapport invalide : sections absentes.")
    if not isinstance(feedback, str) or not feedback.strip():
        raise ValueError("Le commentaire du médecin est obligatoire.")
    if revision_number not in (1, 2, 3):
        raise ValueError("La limite de trois révisions médicales est dépassée.")

    current_sections = [
        {
            "title": section.get("title"),
            "content": section.get("content"),
            "status": section.get("status"),
        }
        for section in report["sections"]
        if isinstance(section, dict)
    ]
    if len(current_sections) != len(report["sections"]):
        raise ValueError("Structure de sections incorrecte.")

    if len(current_sections) != len(REQUIRED_SECTIONS):
        raise ValueError(
            f"Le rapport source doit contenir {len(REQUIRED_SECTIONS)} sections ; "
            f"{len(current_sections)} reçues."
        )

    # Conserver les sections initiales à travers toutes les révisions.
    previous_metadata = report.get("revision_metadata")
    if isinstance(previous_metadata, dict) and isinstance(
        previous_metadata.get("original_sections"), list
    ):
        original_sections = previous_metadata["original_sections"]
    else:
        original_sections = current_sections

    identity = report.get("patient_identity") or {}
    if not isinstance(identity, dict):
        identity = {}
    patient_name = (
        report.get("patient_name")
        or identity.get("full_name")
        or identity.get("display_name")
    )
    protected = {
        "patient_id": report.get("patient_id"),
        "patient_name": patient_name,
        "patient_identity": identity,
        "claims": report.get("claims", []),
        "traceability": report.get("traceability", {}),
        "limitations": report.get("limitations", []),
        "disclaimer": report.get("disclaimer"),
    }

    # Les demandes de présentation seule et de résumé concis suivent un chemin déterministe.
    # Cela évite de demander à un LLM de réécrire les huit sections quand le médecin
    # a seulement demandé des changements de mise en page et un résumé plus court.
    presentation, has_layout_request, summary_request = _presentation_request_options(
        feedback, report.get("presentation") or {}
    )
    if has_layout_request or summary_request:
        revised = dict(report)
        revised_sections = [dict(section) for section in current_sections]
        summary_warning = None

        if summary_request:
            source_summary_section = next(
                (
                    item for item in original_sections
                    if isinstance(item, dict)
                    and item.get("title") == "Synthèse générale"
                ),
                None,
            )
            if source_summary_section is None:
                summary_warning = (
                    "La synthèse initiale de référence est absente ; "
                    "la synthèse n'a pas été raccourcie."
                )
            else:
                extract, word_count, success = _extractive_summary(
                    source_summary_section.get("content", "")
                )
                if success:
                    for item in revised_sections:
                        if item.get("title") == "Synthèse générale":
                            item["content"] = extract
                            break
                else:
                    summary_warning = (
                        f"La synthèse de référence contient {word_count} mots ou "
                        "ne permet pas une réduction extractive sûre entre 140 et 180 mots. "
                        "Le contenu initial a été conservé sans invention."
                    )

        revised["sections"] = revised_sections
        revised["presentation"] = presentation
        revised["revision_warning"] = summary_warning

        history = []
        if isinstance(previous_metadata, dict):
            history = list(previous_metadata.get("revision_history", []))
        history.append({
            "revision_number": revision_number,
            "physician_feedback": feedback.strip(),
            "presentation_applied": dict(presentation),
            "method": "deterministic_presentation_revision",
            "summary_revision_warning": summary_warning,
            "text_revision_applied": bool(summary_request and summary_warning is None),
        })

        revised["revision_metadata"] = {
            "revision_number": revision_number,
            "physician_feedback": feedback.strip(),
            "method": "deterministic_presentation_revision",
            "claims_locked": True,
            "original_sections": original_sections,
            "deterministic_base_sections": current_sections,
            "summary_target_range": [140, 180] if summary_request else None,
            "summary_word_count": (
                word_count if summary_request and summary_warning is None else None
            ),
            "revision_history": history,
        }

        for key, value in protected.items():
            revised[key] = value
        return revised

    system_prompt = """
Tu es un assistant de rédaction chargé d'améliorer un compte rendu de santé.
Tu dois appliquer le commentaire du médecin au rapport fourni.

OBJECTIF DE QUALITÉ RÉDACTIONNELLE :
- Écris en français naturel, professionnel, fluide et cohérent.
- Rédige de vrais paragraphes explicatifs, pas une succession de phrases télégraphiques.
- Évite les phrases excessivement courtes, les listes artificielles et les répétitions.
- La synthèse générale doit rester contextualisée et lisible, avec des transitions logiques.
- Si le médecin demande une synthèse d'une demi-page ou environ 150 mots,
  réécris uniquement « Synthèse générale » entre 140 et 180 mots (hors titre).
  Conserve les faits cliniques rapportés, les éléments fonctionnels, les mesures
  disponibles et les limites essentielles. Supprime les répétitions, pas les faits.
  Si cette longueur est impossible sans perdre une information essentielle, reste
  légèrement plus long et signale la limite dans la formulation.
- Si le médecin demande davantage de contexte, utilise aussi les sections initiales
  fournies pour restaurer les explications qui auraient été trop condensées lors
  d'une révision précédente. N'invente aucun contexte absent des sources.
- Ne modifie que ce que le commentaire demande. Les autres sections doivent rester
  aussi proches que possible du texte actuel.

RÈGLES MÉDICALES ABSOLUES :
- N'ajoute aucun fait, diagnostic, symptôme, résultat, traitement, date ou causalité.
- Ne transforme jamais une donnée déclarative en diagnostic confirmé.
- Ne transforme jamais une donnée absente en résultat négatif.
- Ne modifie pas les chiffres, unités, catégories, négations ou niveaux d'incertitude.
- Ne supprime aucune information clinique substantielle.
- Si une demande implique de modifier un fait ou une interprétation clinique,
  conserve les informations d'origine et indique que cette modification ne peut
  pas être appliquée automatiquement.
- Les claims fournis sont des faits verrouillés : ne les réécris pas et ne les contredis pas.
- L'identité affichée est fournie séparément par l'application ; ne l'invente pas et ne la modifie pas.
- Une demande de remplacer les tableaux par des paragraphes concerne uniquement
  la mise en page PDF ; elle ne doit supprimer aucune donnée ni aucune section.
- Une demande de supprimer l'annexe concerne uniquement l'annexe technique.

CONTRAINTES DE STRUCTURE :
- Le rapport contient exactement huit sections, dans l'ordre reçu.
- Reprends les huit sections dans ta réponse, même celles que tu ne modifies pas.
- Reprends exactement les titres et les statuts reçus.
- Ne fusionne jamais deux sections et n'en supprime aucune.
- Chaque section doit contenir un champ content non vide.
- Réponds uniquement avec un objet JSON valide, sans Markdown ni commentaire,
  sous la forme {"sections":[{"title":"...","content":"...","status":"available"}]}.
"""

    human_payload = {
        "commentaire_medecin": feedback.strip(),
        "numero_revision": revision_number,
        "rapport_actuel": current_sections,
        "sections_initiales_de_reference": original_sections,
        "claims_verrouilles": protected["claims"],
        "limites_a_conserver": protected["limitations"],
        "consigne": (
            "Retourner les huit sections complètes. Pour une demande d'enrichissement, "
            "s'appuyer sur les sections initiales afin de rétablir le contexte sans "
            "ajouter d'information extérieure."
        ),
    }

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=json.dumps(human_payload, ensure_ascii=False, default=str)),
    ]

    # JSON mode et budget supérieur pour limiter les réponses tronquées.
    try:
        response = llm.bind(format="json", num_predict=8192).invoke(messages)
    except Exception:
        try:
            response = llm.bind(num_predict=8192).invoke(messages)
        except Exception:
            response = llm.invoke(messages)

    raw = response.content if hasattr(response, "content") else str(response)
    if isinstance(raw, list):
        raw = "\n".join(
            item.get("text", "") if isinstance(item, dict) else str(item)
            for item in raw
        )

    try:
        parsed = _extract_json_object(raw)
    except ValueError as first_error:
        retry_messages = messages + [
            HumanMessage(content=(
                "Ta réponse précédente est inexploitable ou incomplète. "
                "Retourne un seul objet JSON complet contenant impérativement les "
                "huit sections, dans le bon ordre, sans texte avant ou après."
            ))
        ]
        try:
            response = llm.bind(format="json", num_predict=8192).invoke(retry_messages)
        except Exception:
            try:
                response = llm.bind(num_predict=8192).invoke(retry_messages)
            except Exception:
                response = llm.invoke(retry_messages)

        retry_raw = response.content if hasattr(response, "content") else str(response)
        if isinstance(retry_raw, list):
            retry_raw = "\n".join(
                item.get("text", "") if isinstance(item, dict) else str(item)
                for item in retry_raw
            )
        try:
            parsed = _extract_json_object(retry_raw)
        except ValueError as retry_error:
            raise ValueError(
                "Révision impossible : le modèle n'a pas fourni un JSON complet. "
                f"Détail : {retry_error}"
            ) from first_error

    generated_sections = parsed.get("sections")
    llm_sections_valid = isinstance(generated_sections, list) and bool(generated_sections)

    # Une réponse JSON mal formée sur le plan métier ne doit pas empêcher
    # l'application des changements de présentation déterministes (tableaux,
    # niveau de détail, identité). En revanche, aucune réécriture textuelle
    # n'est déclarée réussie si le modèle n'a pas rendu les sections.
    if not llm_sections_valid:
        generated_sections = []

    # Réassocier les sections par titre quand possible. Si le modèle omet une
    # section, garder son contenu précédent plutôt que perdre tout le rapport.
    generated_by_title = {}
    for item in generated_sections:
        if isinstance(item, dict) and isinstance(item.get("title"), str):
            generated_by_title[item["title"].strip()] = item

    normalized_sections = []
    missing_titles = []

    for index, old in enumerate(current_sections):
        candidate = generated_by_title.get(old["title"])

        # Si les huit éléments sont présents mais que le LLM a légèrement
        # altéré un titre, on récupère le contenu à la même position.
        if candidate is None and len(generated_sections) == len(current_sections):
            positional = generated_sections[index]
            if isinstance(positional, dict):
                candidate = positional

        content = candidate.get("content") if isinstance(candidate, dict) else None

        if not isinstance(content, str) or not content.strip():
            missing_titles.append(old["title"])
            # Une section omise ou vide ne doit jamais effacer le contenu existant.
            content = old["content"]

        normalized_sections.append({
            "title": old["title"],
            "content": content.strip() if isinstance(content, str) else old["content"],
            "status": old["status"],
        })

    # Détecter les consignes de rédaction recopiées par le LLM dans le rapport.
    # Une telle sortie n'est pas du contenu médical : on conserve alors la
    # version précédente de la section plutôt que d'enregistrer l'instruction.
    instruction_echo_markers = (
        "conserve les faits cliniques rapportés",
        "supprime les répétitions, pas les faits",
        "réécris uniquement",
        "la synthèse générale doit rester",
        "le rapport contient exactement huit sections",
        "reprends les huit sections",
        "réponds uniquement avec",
        "longueur obligatoire",
        "commentaire du médecin",
        "sections initiales de référence",
    )
    rejected_instruction_echo_sections = []
    current_by_title = {
        section["title"]: section
        for section in current_sections
        if isinstance(section, dict) and isinstance(section.get("title"), str)
    }

    for section in normalized_sections:
        content_lower = str(section.get("content", "")).casefold()
        marker_hits = [
            marker for marker in instruction_echo_markers
            if marker in content_lower
        ]
        # Un marqueur long et caractéristique suffit ; sinon exiger deux indices
        # pour éviter de rejeter une formulation clinique qui partage un mot.
        is_instruction_echo = (
            len(marker_hits) >= 2
            or any(marker in content_lower for marker in (
                "conserve les faits cliniques rapportés",
                "supprime les répétitions, pas les faits",
                "le rapport contient exactement huit sections",
                "reprends les huit sections",
                "longueur obligatoire",
            ))
        )
        if is_instruction_echo:
            previous = current_by_title.get(section.get("title"))
            if previous is not None:
                section["content"] = previous["content"]
                section["status"] = previous["status"]
                rejected_instruction_echo_sections.append(section["title"])

    # Sections cliniques sensibles : leur contenu est produit de façon
    # déterministe à partir des outils. Une révision éditoriale ne doit jamais
    # pouvoir transformer des exemples fictifs en résultats ou prescriptions
    # réels, ni supprimer les avertissements de sécurité.
    protected_section_titles = {
        "Résultats biologiques",
        "Médicaments",
    }
    restored_protected_sections = []
    # La référence initiale prévaut sur le rapport courant : cela permet
    # aussi de réparer une section qui aurait été altérée lors d'une révision
    # antérieure.
    protected_reference_sections = (
        original_sections if isinstance(original_sections, list) else current_sections
    )
    original_by_title = {
        section["title"]: section
        for section in protected_reference_sections
        if isinstance(section, dict) and isinstance(section.get("title"), str)
    }

    for section in normalized_sections:
        title = section.get("title")
        if title in protected_section_titles:
            original = original_by_title.get(title)
            if original is not None:
                section["content"] = original["content"]
                section["status"] = original["status"]
                restored_protected_sections.append(title)

    revised = dict(report)
    revised["sections"] = normalized_sections

    # Les demandes de mise en forme sont converties en options explicites,
    # indépendantes de la génération de texte par le LLM.
    presentation = dict(report.get("presentation") or {})
    feedback_lower = feedback.casefold()
    # Détection tolérante : les mots peuvent être séparés par des déterminants
    # ("tous les tableaux", "l'ensemble des tableaux") ou compléments ("rédigés").
    paragraph_request = (
        re.search(r"\b(tableau|tableaux)\b", feedback_lower)
        and re.search(r"\b(paragraphe|paragraphes|texte|rédaction|rédigé|rédigés)\b", feedback_lower)
        and re.search(
            r"remplac|convert|transform|pass|présent|mettre|mettre sous|format|sans|plutôt",
            feedback_lower,
        )
    ) or any(term in feedback_lower for term in (
        "sans tableau", "sans tableaux", "pas de tableau", "pas de tableaux",
        "uniquement des paragraphes", "tout en paragraphes",
        "sous forme de paragraphes", "en texte continu",
    ))
    table_request = any(term in feedback_lower for term in (
        "crée des tableaux", "créer des tableaux", "ajoute des tableaux",
        "ajouter des tableaux", "sous forme de tableau", "sous forme de tableaux",
        "présente en tableau", "présenter en tableau",
    ))
    if paragraph_request:
        presentation["use_tables"] = False
    elif table_request:
        presentation["use_tables"] = True

    remove_appendix = any(term in feedback_lower for term in (
        "supprime l'annexe", "supprimer l'annexe", "sans annexe",
        "ne pas afficher l'annexe", "retire l'annexe", "retirer l'annexe",
    ))
    restore_appendix = any(term in feedback_lower for term in (
        "affiche l'annexe", "ajoute l'annexe", "réaffiche l'annexe",
        "remets l'annexe",
    ))
    if remove_appendix:
        presentation["show_audit_appendix"] = False
    elif restore_appendix:
        presentation["show_audit_appendix"] = True

    if any(term in feedback_lower for term in (
        "demi-page", "une demi page", "150 mots", "environ 150 mots",
        "synthèse courte", "synthese courte", "raccourcis la synthèse",
        "raccourcir la synthèse", "plus concis", "plus concise",
        "rendre la synthèse plus concise", "raccourcir",
        "résumer davantage", "moins long", "plus court"
    )):
        presentation["detail_level"] = "concise"
        presentation["summary_target_words"] = 160
    elif any(term in feedback_lower for term in (
        "plus détaillé", "plus détaillée", "davantage de détails", "développer"
    )):
        presentation["detail_level"] = "detailed"
        presentation.pop("summary_target_words", None)
    revised["presentation"] = presentation

    summary_revision_warning = None
    if presentation.get("summary_target_words"):
        summary_section = next(
            (item for item in normalized_sections if item.get("title") == "Synthèse générale"),
            None,
        )
        if summary_section is not None:
            # Deuxième passe dédiée : le premier JSON global du modèle ignore
            # parfois la contrainte de longueur. On isole donc la synthèse.
            for attempt in range(4):
                summary_text = str(summary_section.get("content", ""))
                summary_word_count = len(re.findall(r"\b[\wÀ-ÿ'-]+\b", summary_text))
                if 140 <= summary_word_count <= 180:
                    break
                retry_prompt = [
                    SystemMessage(content=(
                        "Tu es rédacteur médical. Réécris la synthèse fournie en français "
                        "professionnel, entre 140 et 180 mots exactement. Conserve les "
                        "faits présents, les éléments fonctionnels, les mesures et les "
                        "limites essentielles. N'ajoute aucun fait. Réponds uniquement "
                        "avec le texte de la synthèse, sans titre, sans commentaire et "
                        "sans liste. Mets en **gras** les informations importantes."
                    )),
                    HumanMessage(content=json.dumps({
                        "synthese_actuelle": summary_text,
                        "sections_initiales_de_reference": original_sections,
                        "claims_verrouilles": protected["claims"],
                        "longueur_obligatoire": "140 à 180 mots",
                    }, ensure_ascii=False, default=str)),
                ]
                try:
                    response = llm.invoke(retry_prompt)
                    candidate = response.content if hasattr(response, "content") else str(response)
                    if isinstance(candidate, list):
                        candidate = "\n".join(
                            part.get("text", "") if isinstance(part, dict) else str(part)
                            for part in candidate
                        )
                    candidate = str(candidate).strip().strip('"')
                    candidate = re.sub(r"^```(?:text|markdown)?\s*|\s*```$", "", candidate, flags=re.IGNORECASE).strip()
                    candidate_count = len(re.findall(r"\b[\wÀ-ÿ'-]+\b", candidate))
                    if 140 <= candidate_count <= 180:
                        summary_section["content"] = candidate
                        summary_word_count = candidate_count
                        break
                except Exception as error:
                    print(f"[Writer] Dedicated summary rewrite failed: {error}")
            else:
                summary_word_count = len(re.findall(
                    r"\b[\wÀ-ÿ'-]+\b", str(summary_section.get("content", ""))
                ))
            # Dernier recours extractif : ne crée aucun fait et ne coupe pas
            # une phrase. On sélectionne les phrases existantes les plus utiles.
            if not 140 <= summary_word_count <= 180:
                source_text = str(summary_section.get("content", ""))
                sentences = [
                    part.strip() for part in re.split(
                        r"(?<=[.!?])\s+(?=[A-ZÀ-ÖØ-Þ])", source_text
                    ) if part.strip()
                ]
                priorities = (
                    "réponse positive", "réponses positives", "asthme", "diabète",
                    "cancer", "bpco", "arthrite", "difficulté", "fonctionnel",
                    "réponse négative", "imc", "taille", "poids", "tabag",
                    "cigarette", "alcool", "données", "diagnostic", "biologique",
                    "médicament", "traitement", "manquante", "inconnue",
                )
                ranked = sorted(
                    enumerate(sentences),
                    key=lambda pair: (
                        -sum(term in pair[1].casefold() for term in priorities),
                        pair[0],
                    ),
                )
                selected = []
                selected_count = 0
                for _, sentence in ranked:
                    count = len(re.findall(r"\b[\wÀ-ÿ'-]+\b", sentence))
                    if count and selected_count + count <= 175:
                        selected.append(sentence)
                        selected_count += count
                # Si le premier passage est trop court, compléter dans l'ordre source.
                if selected_count < 140:
                    for sentence in sentences:
                        if sentence in selected:
                            continue
                        count = len(re.findall(r"\b[\wÀ-ÿ'-]+\b", sentence))
                        if selected_count + count <= 180:
                            selected.append(sentence)
                            selected_count += count
                        if selected_count >= 140:
                            break
                if 140 <= selected_count <= 180:
                    # Rétablit l'ordre de la source après la sélection par pertinence.
                    selected_set = set(selected)
                    summary_section["content"] = " ".join(
                        sentence for sentence in sentences if sentence in selected_set
                    )
                    summary_word_count = selected_count

            if not 140 <= summary_word_count <= 180:
                summary_revision_warning = (
                    f"La synthèse générale contient {summary_word_count} mots ; "
                    "la cible demandée était de 140 à 180 mots. "
                    "La réécriture automatique n'a pas atteint la longueur demandée."
                )

    # L'identité affichée est une métadonnée contrôlée par l'application,
    # jamais une information à inventer par le modèle.
    if patient_name:
        revised["patient_name"] = patient_name
    if identity:
        revised["patient_identity"] = identity

    instruction_echo_warning = None
    if rejected_instruction_echo_sections:
        instruction_echo_warning = (
            "Le modèle a recopié une ou plusieurs consignes de rédaction dans "
            "le contenu. Les sections concernées ont été conservées dans leur "
            "version précédente : "
            + ", ".join(rejected_instruction_echo_sections)
            + "."
        )

    history = []
    if isinstance(previous_metadata, dict):
        history = list(previous_metadata.get("revision_history", []))
    history.append({
        "revision_number": revision_number,
        "physician_feedback": feedback.strip(),
        "omitted_sections_kept_unchanged": missing_titles,
        "protected_sections_restored": restored_protected_sections,
        "instruction_echo_sections_rejected": rejected_instruction_echo_sections,
        "presentation_applied": dict(revised.get("presentation") or {}),
        "llm_sections_received": llm_sections_valid,
        "text_revision_applied": llm_sections_valid,
        "summary_revision_warning": summary_revision_warning,
        "revision_warning": " ".join(
            warning for warning in (
                summary_revision_warning,
                instruction_echo_warning,
                None if llm_sections_valid else (
                    "Le modèle n'a pas retourné les sections attendues. "
                    "Le texte médical a été conservé ; seules les options de présentation "
                    "déterministes ont été appliquées."
                ),
            ) if warning
        ) or None,
    })

    revised["revision_warning"] = " ".join(
        warning for warning in (
            summary_revision_warning,
            instruction_echo_warning,
        ) if warning
    ) or None
    revised["revision_metadata"] = {
        "revision_number": revision_number,
        "physician_feedback": feedback.strip(),
        "method": "ollama_editorial_rewrite",
        "claims_locked": True,
        "original_sections": original_sections,
        "revision_history": history,
    }

    # Restauration explicite des champs factuels protégés.
    for key, value in protected.items():
        revised[key] = value

    return revised
