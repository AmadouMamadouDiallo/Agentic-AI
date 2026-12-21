import json
import re
from collections import Counter
from typing import Any, Optional

from pydantic import BaseModel, Field

from src.agents.writer import (
    _synthetic_records,
    build_claims,
    build_deterministic_sections,
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

REQUIRED_SECTION_TITLES = [
    "Identification du patient",
    "Informations générales",
    "Conditions de santé rapportées",
    "Indicateurs descriptifs",
    "Résultats biologiques",
    "Médicaments",
    "Qualité des données et limites",
    "Synthèse générale",
]

ALLOWED_SECTION_STATUSES = {
    "available",
    "partially_available",
    "not_available",
    "synthetic_demo_only",
}

ALLOWED_SOURCE_TOOLS = {
    "patient_lookup",
    "get_history",
    "get_lab_results",
    "get_medications",
    "data_analysis",
    "validate_data",
}


# ============================================================
# 2. MODÈLES PYDANTIC
# ============================================================

class VerificationFinding(BaseModel):
    category: str
    severity: str
    message: str
    claim: Optional[str] = None
    source_field: Optional[str] = None


class VerifierReport(BaseModel):
    status: str
    findings: list[VerificationFinding] = Field(default_factory=list)
    verified_claims: list[str] = Field(default_factory=list)
    correction_required: bool = False
    summary: str = ""


# ============================================================
# 3. HELPERS
# ============================================================

def add_finding(
    findings: list,
    category: str,
    message: str,
    claim: Optional[str] = None,
    source_field: Optional[str] = None,
    severity: str = "error",
) -> None:
    findings.append(
        VerificationFinding(
            category=category,
            severity=severity,
            message=message,
            claim=claim,
            source_field=source_field,
        )
    )


def normalize_id(value: Any) -> str:
    """Normalise les identifiants numériques pour que 1 et 1.0 soient traités de la même façon."""
    if value is None:
        return ""
    text = str(value).strip()
    if text.endswith(".0"):
        text = text[:-2]
    return text


def resolve_source_path(tool_results: dict, source_path: str) -> tuple[bool, Any]:
    """Résout un chemin source pointé, par exemple patient_lookup.patient.PatientID."""
    if not isinstance(source_path, str):
        return False, None

    parts = source_path.split(".")
    if len(parts) < 2 or parts[0] not in tool_results:
        return False, None

    current = tool_results[parts[0]]
    for part in parts[1:]:
        if isinstance(current, dict):
            if part not in current:
                return False, None
            current = current[part]
        elif isinstance(current, list):
            try:
                current = current[int(part)]
            except (ValueError, IndexError):
                return False, None
        else:
            return False, None

    return True, current


def to_plain_dict(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump()
    return value


# ============================================================
# 4. IDENTITÉ DU PATIENT
# ============================================================

def verify_patient_identity(report: dict, tool_results: dict, findings: list) -> bool:
    lookup = tool_results.get("patient_lookup")

    if not isinstance(lookup, dict) or lookup.get("status") != "success":
        add_finding(
            findings,
            "patient_lookup_failed",
            "Un résultat patient_lookup valide est requis.",
        )
        return False

    patient = lookup.get("patient")
    if not isinstance(patient, dict):
        add_finding(
            findings,
            "invalid_patient_record",
            "Le dossier patient est absent ou invalide.",
        )
        return False

    source_id = patient.get("PatientID")
    report_id = report.get("patient_id")

    if source_id is None or report_id is None:
        add_finding(
            findings,
            "missing_patient_id",
            "L’identifiant patient est absent de la source ou du rapport.",
        )
        return False

    if normalize_id(source_id) != normalize_id(report_id):
        add_finding(
            findings,
            "patient_id_mismatch",
            (
                f"L’identifiant du rapport '{report_id}' ne correspond pas "
                f"à celui de la source '{source_id}'."
            ),
        )
        return False

    return True


# ============================================================
# 5. VÉRIFICATION DES SECTIONS
# ============================================================

def verify_sections(report: dict, tool_results: dict, findings: list) -> bool:
    """
    Vérifie la structure exacte en huit sections.
    Les rapports initiaux doivent correspondre exactement au texte déterministe. Les rapports
    révisés par le médecin ne peuvent changer que la rédaction ; titres/statuts et affirmations restent verrouillés.
    """
    sections = report.get("sections")

    if not isinstance(sections, list):
        add_finding(
            findings,
            "invalid_sections",
            "Le champ sections doit être une liste.",
        )
        return False

    if any(not isinstance(section, dict) for section in sections):
        add_finding(
            findings,
            "invalid_section",
            "Chaque section doit être un objet contenant title, content et status.",
        )
        return False

    actual_titles = [section.get("title") for section in sections]
    if actual_titles != REQUIRED_SECTION_TITLES:
        add_finding(
            findings,
            "section_structure_mismatch",
            "Le rapport doit contenir les huit sections obligatoires dans l’ordre attendu.",
        )
        return False

    try:
        patient = tool_results["patient_lookup"]["patient"]
        expected_sections = build_deterministic_sections(
            str(patient["PatientID"]),
            tool_results,
        )
    except (KeyError, TypeError, ValueError) as error:
        add_finding(
            findings,
            "section_reference_generation_failed",
            f"Impossible de reconstruire les sections depuis les sources : {error}",
        )
        return False

    if len(sections) != len(expected_sections):
        add_finding(
            findings,
            "section_count_mismatch",
            "Le nombre de sections ne correspond pas au nombre attendu.",
        )
        return False

    revised = isinstance(report.get("revision_metadata"), dict)
    all_valid = True
    for index, (actual, expected) in enumerate(zip(sections, expected_sections)):
        # Les statuts sont des métadonnées contrôlées, jamais modifiables par le LLM/l'éditeur.
        actual_status = actual.get("status")
        if (
            not isinstance(actual_status, str)
            or actual_status not in ALLOWED_SECTION_STATUSES
        ):
            add_finding(
                findings,
                "invalid_section_status",
                f"Statut inconnu pour la section '{expected['title']}' : {actual_status!r}.",
                claim=str(actual_status),
                source_field=f"sections[{index}].status",
            )
            all_valid = False

        # Les titres et statuts de disponibilité doivent correspondre à la sortie du Writer déterministe.
        for field in ("title", "status"):
            if actual.get(field) != expected.get(field):
                add_finding(
                    findings,
                    "section_structure_mismatch",
                    f"La section '{expected['title']}' a un champ structurel invalide ({field}).",
                    claim=str(actual.get(field)),
                    source_field=f"sections[{index}].{field}",
                )
                all_valid = False

        content = actual.get("content")
        if not isinstance(content, str) or not content.strip():
            add_finding(
                findings, "empty_section_content",
                f"La section '{expected['title']}' est vide.",
                source_field=f"sections[{index}].content",
            )
            all_valid = False
        elif expected.get("title") == "Résultats biologiques":
            lab_result = tool_results.get("get_lab_results") or {}
            expected_has_synthetic = bool(
                _synthetic_records(lab_result, "lab_results")
            )
            if expected_has_synthetic and ("fictifs" not in content.lower() or not ("non mesur" in content.lower() or "pas été mesur" in content.lower()) or "non utilisable" not in content.lower()):
                add_finding(findings, "synthetic_lab_warning_missing",
                            "La section biologique doit conserver les avertissements indiquant que les valeurs sont fictives, non mesurées et non utilisables cliniquement.",
                            source_field=f"sections[{index}].content")
                all_valid = False
            if not revised and content != expected.get("content"):
                add_finding(findings, "section_content_mismatch",
                            f"La section '{expected['title']}' ne correspond pas au contenu déterministe.",
                            claim=str(content), source_field=f"sections[{index}].content")
                all_valid = False
            elif revised:
                source_text = expected.get("content", "") or ""
                number_pattern = r"(?<![A-Za-z])[-+]?\d+(?:[.,]\d+)?%?(?![A-Za-z])"
                source_numbers = Counter(re.findall(number_pattern, source_text))
                revised_numbers = Counter(re.findall(number_pattern, content))
                added_numbers = list((revised_numbers - source_numbers).elements())
                if added_numbers:
                    add_finding(findings, "revision_numeric_drift",
                                f"La section '{expected['title']}' introduit ou modifie des valeurs numériques verrouillées.",
                                claim=f"Nouvelles valeurs non présentes dans la source: {added_numbers}",
                                source_field=f"sections[{index}].content")
                    all_valid = False
        elif expected.get("title") == "Médicaments":
            medication_result = tool_results.get("get_medications") or {}
            expected_has_synthetic = bool(
                _synthetic_records(medication_result, "medications")
            )
            if expected_has_synthetic and ("fictif" not in content.lower() or "pas des prescriptions" not in content.lower() or "traitement réel" not in content.lower()):
                add_finding(findings, "synthetic_medication_warning_missing",
                            "La section médicaments doit préciser que les classes sont fictives, ne sont pas des prescriptions et ne décrivent pas le traitement réel.",
                            source_field=f"sections[{index}].content")
                all_valid = False
            if not revised and content != expected.get("content"):
                add_finding(findings, "section_content_mismatch",
                            f"La section '{expected['title']}' ne correspond pas au contenu déterministe.",
                            claim=str(content), source_field=f"sections[{index}].content")
                all_valid = False
            elif revised:
                source_text = expected.get("content", "") or ""
                number_pattern = r"(?<![A-Za-z])[-+]?\d+(?:[.,]\d+)?%?(?![A-Za-z])"
                source_numbers = Counter(re.findall(number_pattern, source_text))
                revised_numbers = Counter(re.findall(number_pattern, content))
                added_numbers = list((revised_numbers - source_numbers).elements())
                if added_numbers:
                    add_finding(findings, "revision_numeric_drift",
                                f"La section '{expected['title']}' introduit ou modifie des valeurs numériques verrouillées.",
                                claim=f"Nouvelles valeurs non présentes dans la source: {added_numbers}",
                                source_field=f"sections[{index}].content")
                    all_valid = False
        elif not revised and content != expected.get("content"):
            add_finding(
                findings,
                "section_content_mismatch",
                f"La section '{expected['title']}' ne correspond pas au contenu déterministe.",
                claim=str(content),
                source_field=f"sections[{index}].content",
            )
            all_valid = False
        elif revised:
            # Une réécriture éditoriale demandée par le médecin peut condenser N'IMPORTE QUELLE section,
            # l'omission de nombres sources est donc autorisée. Les nouveaux nombres sont
            # toujours rejetés, sauf si le nombre exact existe déjà dans la même
            # section source déterministe. C'est une protection numérique prudente,
            # pas une preuve d'implication sémantique/clinique : les affirmations structurées ci-dessous
            # restent reconstruites indépendamment et comparées à l'identique.
            source_text = expected.get("content", "") or ""
            number_pattern = r"(?<![A-Za-z])[-+]?\d+(?:[.,]\d+)?%?(?![A-Za-z])"
            source_numbers = Counter(re.findall(number_pattern, source_text))
            revised_numbers = Counter(re.findall(number_pattern, content))
            added_numbers = list((revised_numbers - source_numbers).elements())
            numeric_drift = bool(added_numbers)
            if numeric_drift:
                add_finding(
                    findings,
                    "revision_numeric_drift",
                    f"La section '{expected['title']}' introduit ou modifie des valeurs numériques verrouillées.",
                    claim=f"Nouvelles valeurs non présentes dans la source: {added_numbers}",
                    source_field=f"sections[{index}].content",
                )
                all_valid = False

    # Un marqueur de révision doit être bien formé et ses affirmations protégées doivent toujours
    # passer la reconstruction exacte depuis la source effectuée par verify_claims().
    if revised:
        metadata = report["revision_metadata"]
        revision_number = metadata.get("revision_number")
        history = metadata.get("revision_history")
        method = metadata.get("method")
        if (method not in {"ollama_editorial_rewrite", "deterministic_presentation_revision"}
                or metadata.get("claims_locked") is not True
                or not isinstance(revision_number, int)
                or revision_number not in (1, 2, 3)
                or not isinstance(history, list)
                or len(history) != revision_number):
            add_finding(findings, "invalid_revision_metadata",
                        "Les métadonnées ou l'historique de révision sont invalides.")
            all_valid = False

        # Une révision déterministe de présentation seule est ancrée aux sections
        # reconstruites à partir des résultats fiables des outils, jamais aux seules métadonnées modifiables.
        if method == "deterministic_presentation_revision":
            original_sections = metadata.get("original_sections")
            if not isinstance(original_sections, list):
                add_finding(
                    findings, "invalid_revision_reference",
                    "Les sections initiales de référence sont absentes."
                )
                all_valid = False
            else:
                def _section_signature(items):
                    if not isinstance(items, list):
                        return None
                    return [
                        (
                            item.get("title"),
                            item.get("content"),
                            item.get("status"),
                        )
                        for item in items
                        if isinstance(item, dict)
                    ]

                # La référence originale stockée doit correspondre exactement à une nouvelle
                # reconstruction déterministe à partir de tool_results.
                if _section_signature(original_sections) != _section_signature(expected_sections):
                    add_finding(
                        findings, "tampered_revision_reference",
                        "La référence initiale de la révision ne correspond pas aux données sources."
                    )
                    all_valid = False

                original_by_title = {
                    item.get("title"): item for item in expected_sections
                    if isinstance(item, dict) and isinstance(item.get("title"), str)
                }

                for index, actual in enumerate(sections):
                    title = actual.get("title")
                    content = actual.get("content", "")
                    source = original_by_title.get(title)
                    if source is None:
                        add_finding(
                            findings, "revision_reference_section_missing",
                            f"La section source '{title}' est absente.",
                            source_field=f"sections[{index}].content"
                        )
                        all_valid = False
                        continue

                    if title != "Synthèse générale":
                        if content != source.get("content"):
                            add_finding(
                                findings, "unauthorized_section_rewrite",
                                f"La section '{title}' a été modifiée alors que la révision était limitée à la présentation et à la synthèse.",
                                source_field=f"sections[{index}].content"
                            )
                            all_valid = False
                    else:
                        source_text = re.sub(r"\*\*", "", str(source.get("content", "")))
                        revised_text = re.sub(r"\*\*", "", str(content))
                        sentence_pattern = r"(?<=[.!?])\s+(?=[A-ZÀ-ÖØ-Þ])"

                        def _normalize_sentence(value):
                            return re.sub(r"\s+", " ", value).strip()

                        source_sentences = {
                            _normalize_sentence(part)
                            for part in re.split(sentence_pattern, source_text)
                            if part.strip()
                        }
                        revised_sentences = [
                            _normalize_sentence(part)
                            for part in re.split(sentence_pattern, revised_text)
                            if part.strip()
                        ]
                        unsupported = [
                            sentence for sentence in revised_sentences
                            if sentence not in source_sentences
                        ]
                        if unsupported:
                            add_finding(
                                findings, "non_extractive_summary",
                                "La synthèse révisée contient des phrases qui ne proviennent pas de la synthèse reconstruite depuis les données sources.",
                                claim="; ".join(unsupported[:3]),
                                source_field=f"sections[{index}].content"
                            )
                            all_valid = False

                        # Si le médecin a explicitement demandé un résumé d'une demi-page,
                        # la longueur cible est une règle d'acceptation stricte.
                        presentation = report.get("presentation") or {}
                        target_range = metadata.get("summary_target_range")
                        target_requested = (
                            isinstance(presentation, dict)
                            and presentation.get("summary_target_words") is not None
                        )
                        if target_requested:
                            minimum, maximum = (140, 180)
                            actual_word_count = len(
                                re.findall(r"\b[\wÀ-ÿ'-]+\b", revised_text)
                            )
                            if not minimum <= actual_word_count <= maximum:
                                add_finding(
                                    findings, "summary_length_not_met",
                                    f"La synthèse générale contient {actual_word_count} mots ; la longueur demandée est de {minimum} à {maximum} mots.",
                                    source_field=f"sections[{index}].content"
                                )
                                all_valid = False
                            if target_range not in (None, [140, 180], (140, 180)):
                                add_finding(
                                    findings, "invalid_summary_target",
                                    "La plage de longueur enregistrée pour la synthèse est invalide."
                                )
                                all_valid = False

                        warning = report.get("revision_warning")
                        if warning:
                            add_finding(
                                findings, "summary_revision_incomplete",
                                f"La révision n'a pas satisfait toutes les contraintes : {warning}",
                                source_field=f"sections[{index}].content"
                            )
                            all_valid = False


    return all_valid


# ============================================================
# 6. SOURCE DES AFFIRMATIONS ET VÉRIFICATION DES FAITS
# ============================================================

def verify_claims(report: dict, tool_results: dict, findings: list) -> list[str]:
    """
    Valide la structure des affirmations et leurs chemins sources, puis compare la liste complète
    des affirmations avec celles reconstruites de façon déterministe par le Writer actuel.
    """
    claims = report.get("claims")

    if not isinstance(claims, list):
        add_finding(
            findings,
            "invalid_claims",
            "Le champ claims doit être une liste.",
        )
        return []

    if not claims:
        add_finding(
            findings,
            "missing_claims",
            "Aucune affirmation factuelle n’a été fournie pour vérification.",
        )
        return []

    for index, claim in enumerate(claims):
        if not isinstance(claim, dict):
            add_finding(
                findings,
                "invalid_claim",
                f"L’affirmation {index + 1} n’est pas un objet valide.",
            )
            continue

        text = claim.get("text")
        source_tools = claim.get("source_tools")
        source_fields = claim.get("source_fields")

        if not isinstance(text, str) or not text.strip():
            add_finding(
                findings,
                "empty_claim",
                f"L’affirmation {index + 1} ne contient pas de texte valide.",
            )
            continue

        if (
            not isinstance(source_tools, list)
            or not isinstance(source_fields, list)
            or not source_tools
            or not source_fields
            or len(source_tools) != len(source_fields)
        ):
            add_finding(
                findings,
                "invalid_claim_sources",
                f"Les sources de l’affirmation {index + 1} sont absentes ou incohérentes.",
                claim=text,
            )
            continue

        for tool, field in zip(source_tools, source_fields):
            if tool not in ALLOWED_SOURCE_TOOLS:
                add_finding(
                    findings,
                    "invalid_source_tool",
                    f"Outil source non autorisé pour l’affirmation {index + 1} : '{tool}'.",
                    claim=text,
                    source_field=str(field),
                )
                continue

            if not isinstance(field, str) or not field.startswith(tool + "."):
                add_finding(
                    findings,
                    "source_tool_mismatch",
                    f"Le chemin source de l’affirmation {index + 1} ne correspond pas à son outil.",
                    claim=text,
                    source_field=str(field),
                )
                continue

            exists, _ = resolve_source_path(tool_results, field)
            if not exists:
                add_finding(
                    findings,
                    "missing_source_value",
                    f"L’affirmation {index + 1} référence un chemin source absent.",
                    claim=text,
                    source_field=field,
                )

    try:
        expected_claims = build_claims(tool_results)
    except Exception as error:
        add_finding(
            findings,
            "claim_reference_generation_failed",
            f"Impossible de reconstruire les affirmations depuis les sources : {error}",
        )
        return []

    actual_normalized = [to_plain_dict(claim) for claim in claims]
    if actual_normalized != expected_claims:
        add_finding(
            findings,
            "claims_do_not_match_sources",
            (
                "Les affirmations du rapport ne correspondent pas exactement "
                "à celles reconstruites par le Writer depuis les outils fiables."
            ),
        )
        return []

    return [claim["text"] for claim in expected_claims]


# ============================================================
# 7. MOTEUR DE VÉRIFICATION DÉTERMINISTE
# ============================================================


def verify_synthetic_provenance(tool_results: dict, findings: list) -> bool:
    """
    Valide le contrat de provenance des données de démo (analyses et médicaments).

    Les exemples synthétiques ne sont acceptés que si les marqueurs au niveau de l'outil
    et au niveau de l'enregistrement sont présents. Ils ne sont jamais traités comme de vraies
    mesures cliniques ou prescriptions.
    """
    valid = True
    specifications = (
        ("get_lab_results", "lab_results", "Résultats biologiques"),
        ("get_medications", "medications", "Médicaments"),
    )

    for tool_name, collection, label in specifications:
        result = tool_results.get(tool_name)
        if result is None:
            continue
        if not isinstance(result, dict):
            add_finding(
                findings,
                "invalid_clinical_tool_result",
                f"{label} : la réponse de l'outil doit être un dictionnaire.",
                source_field=tool_name,
            )
            valid = False
            continue

        # Le dataset actuel ne contient ni vrais résultats d'analyses ni prescriptions.
        real_data = result.get("real_data")
        if isinstance(real_data, dict) and real_data.get("status") == "success":
            add_finding(
                findings,
                "unexpected_real_clinical_data",
                f"{label} : la source réelle est déclarée disponible alors que "
                "ce flux de démonstration ne doit pas présenter de données "
                "cliniques non documentées.",
                source_field=f"{tool_name}.real_data.status",
            )
            valid = False

        synthetic_data = result.get("synthetic_data")
        if synthetic_data is None:
            continue
        if not isinstance(synthetic_data, dict):
            add_finding(
                findings,
                "invalid_synthetic_container",
                f"{label} : le conteneur synthetic_data est invalide.",
                source_field=f"{tool_name}.synthetic_data",
            )
            valid = False
            continue

        records = synthetic_data.get(collection, [])
        if records is None:
            records = []
        if not isinstance(records, list):
            add_finding(
                findings,
                "invalid_synthetic_records",
                f"{label} : la liste des enregistrements synthétiques est invalide.",
                source_field=f"{tool_name}.synthetic_data.{collection}",
            )
            valid = False
            continue

        has_records = bool(records)
        if has_records:
            if (
                synthetic_data.get("source") != "synthetic_demo"
                or synthetic_data.get("is_synthetic") is not True
                or synthetic_data.get("not_for_clinical_use") is not True
            ):
                add_finding(
                    findings,
                    "missing_synthetic_global_markers",
                    f"{label} : les marqueurs globaux de provenance synthétique "
                    "sont absents ou invalides.",
                    source_field=f"{tool_name}.synthetic_data",
                )
                valid = False

            if result.get("status") != "synthetic_demo_only":
                add_finding(
                    findings,
                    "synthetic_tool_status_mismatch",
                    f"{label} : une réponse contenant des exemples synthétiques "
                    "doit porter le statut 'synthetic_demo_only'.",
                    claim=str(result.get("status")),
                    source_field=f"{tool_name}.status",
                )
                valid = False

        for index, row in enumerate(records):
            if (
                not isinstance(row, dict)
                or row.get("source") != "synthetic_demo"
                or row.get("is_synthetic") not in (1, True)
                or row.get("not_for_clinical_use") not in (1, True)
            ):
                add_finding(
                    findings,
                    "missing_synthetic_record_markers",
                    f"{label} : l'enregistrement {index} ne porte pas "
                    "les marqueurs obligatoires.",
                    source_field=(
                        f"{tool_name}.synthetic_data.{collection}.{index}"
                    ),
                )
                valid = False

    return valid


def deterministic_verification(report: dict, tool_results: dict) -> dict:
    findings = []

    print("[Verifier] Vérification de l’identité du patient...")
    verify_patient_identity(report, tool_results, findings)

    print("[Verifier] Vérification des huit sections et de leur contenu...")
    verify_sections(report, tool_results, findings)

    print("[Verifier] Vérification de la provenance des données synthétiques...")
    verify_synthetic_provenance(tool_results, findings)

    print("[Verifier] Vérification des affirmations et de leur traçabilité...")
    verified_claims = verify_claims(report, tool_results, findings)

    has_errors = any(item.severity == "error" for item in findings)

    return {
        "status": "invalid" if has_errors else "valid",
        "findings": findings,
        "verified_claims": verified_claims,
    }


# ============================================================
# 8. VERIFIER PRINCIPAL
# ============================================================

def verifier(report: dict, tool_results: dict) -> dict:
    print("\n[Verifier] Starting deterministic verification...")

    try:
        if not isinstance(report, dict):
            raise ValueError("Le rapport doit être un dictionnaire.")

        if not isinstance(tool_results, dict):
            raise ValueError("Les résultats des outils doivent être un dictionnaire.")

        result = deterministic_verification(report, tool_results)
        final_status = result["status"]
        findings = result["findings"]

        summary = (
            "Les huit sections et les affirmations correspondent aux références "
            "reconstruites depuis les résultats des outils."
            if final_status == "valid"
            else (
                "Le rapport contient des problèmes d’identité, de structure, "
                "de contenu ou de traçabilité. Une correction est nécessaire."
            )
        )

        verification = VerifierReport(
            status=final_status,
            findings=findings,
            verified_claims=result["verified_claims"],
            correction_required=(final_status != "valid"),
            summary=summary,
        )

        print("[Verifier] Vérification terminée.")
        print("[Verifier] Status:", final_status)
        print("[Verifier] Verified claims:", len(result["verified_claims"]))
        print("[Verifier] Findings:", len(findings))

        return {
            "status": "success",
            "message": "Vérification terminée.",
            "verification": verification.model_dump(),
        }

    except Exception as error:
        print("[Verifier] Erreur d’exécution :", repr(error))
        return {
            "status": "verification_error",
            "message": str(error),
            "verification": None,
        }


# ============================================================
# 9. TESTS MANUELS
# ============================================================

if __name__ == "__main__":
    from copy import deepcopy

    from src.tools.patient_lookup import patient_lookup
    from src.tools.get_history import get_history
    from src.tools.data_analysis import data_analysis
    from src.tools.validate_data import validate_data
    from src.tools.get_lab_results import get_lab_results
    from src.tools.get_medications import get_medications
    from src.agents.writer import writer

    patient_id = "1"
    objective = (
        "Prepare a health summary for patient 1 including reported "
        "conditions and available indicators."
    )

    print("\n========== VERIFIER TEST ==========")

    print("\n[1/4] Retrieving patient data...")
    tool_results = {
        "patient_lookup": patient_lookup(patient_id),
        "get_history": get_history(patient_id),
        "data_analysis": data_analysis(patient_id),
        "validate_data": validate_data(patient_id),
        "get_lab_results": get_lab_results(patient_id),
        "get_medications": get_medications(patient_id),
    }

    print("\n[2/4] Generating Writer report...")
    writer_result = writer(
        patient_id=patient_id,
        objective=objective,
        tool_results=tool_results,
        safety_notes=[
            "The dataset does not contain detailed laboratory measurements.",
            "The dataset does not contain medication prescriptions.",
            "Health conditions are based on self-reported information.",
        ],
    )

    if writer_result.get("status") != "success":
        raise SystemExit("Writer failed: " + str(writer_result.get("message")))

    report = writer_result["report"]

    print("\n[3/4] Verifying the original report...")
    valid_result = verifier(report, tool_results)
    print(json.dumps(valid_result, indent=4, ensure_ascii=False, default=str))

    if (
        valid_result.get("status") != "success"
        or valid_result.get("verification", {}).get("status") != "valid"
    ):
        raise SystemExit("Le rapport initial du Writer n’a pas passé la vérification.")

    print("\n[4/4] Running a negative test (tampered section)...")
    tampered_report = deepcopy(report)
    tampered_report["sections"][1]["content"] += (
        "\nAffirmation non étayée ajoutée pour tester le Verifier."
    )

    tampered_result = verifier(tampered_report, tool_results)
    tampered_status = (
        tampered_result.get("verification", {}).get("status")
        if tampered_result.get("status") == "success"
        else "verification_error"
    )

    print("Statut du rapport altéré :", tampered_status)

    if tampered_status != "invalid":
        raise SystemExit(
            "Échec du test négatif : le texte modifié n’a pas été rejeté."
        )

    print("\n========== VERIFIER TEST PASSED ==========")
    print("Test positif : rapport valide accepté.")
    print("Test négatif : texte non étayé ajouté rejeté.")
