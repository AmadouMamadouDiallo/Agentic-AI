import copy
import json

from src.config import MAX_RETRIES
from src.agents.writer import (
    _synthetic_records,
    build_claims,
    build_deterministic_sections,
)
from src.agents.verifier import verifier


# Garder ces valeurs alignées avec le Writer V3.2.
DEFAULT_PRESENTATION = {
    "detail_level": "detailed",
    "organization": "section_based",
    "structure": "mixed",
    "chronology": "no_clear_timeline",
}

DEFAULT_LIMITATIONS = [
    "Le dataset ne contient pas de mesures biologiques détaillées.",
    "Le dataset ne contient pas de prescriptions médicamenteuses.",
    "Le dataset ne fournit pas d'historique hospitalier chronologique complet.",
    "Les conditions rapportées ne constituent pas des diagnostics médicalement confirmés.",
]

DEFAULT_DISCLAIMER = (
    "Ce document constitue une synthèse informative fondée sur les données "
    "disponibles. Il ne constitue ni un diagnostic médical ni une "
    "recommandation thérapeutique."
)

TRACEABILITY_POLICY = (
    "Les faits directs, calculs, regroupements descriptifs et cooccurrences "
    "explicites sont représentés par des claims reconstruisibles."
)


# ============================================================
# 1. HELPERS
# ============================================================

def report_to_dict(report):
    """Convertit un rapport Pydantic ou un dictionnaire en dictionnaire simple."""
    if hasattr(report, "model_dump"):
        return report.model_dump()
    if isinstance(report, dict):
        return copy.deepcopy(report)
    raise TypeError("Report must be a dictionary or a Pydantic model.")


def get_verification_data(result):
    """Extrait l'objet de vérification imbriqué dans la sortie du Verifier."""
    if not isinstance(result, dict):
        return {}
    verification = result.get("verification")
    if isinstance(verification, dict):
        return verification
    return result


def get_verification_status(result):
    return get_verification_data(result).get("status", "unknown")


def get_patient_id_from_sources(tool_results):
    lookup = tool_results.get("patient_lookup", {})
    patient = lookup.get("patient", {}) if isinstance(lookup, dict) else {}
    patient_id = patient.get("PatientID") if isinstance(patient, dict) else None

    if patient_id is None:
        raise ValueError(
            "Cannot correct the report: patient_lookup does not contain PatientID."
        )

    return str(patient_id)


def build_traceability_summary(claims):
    """Reconstruit le résumé de traçabilité V3.2 à partir des affirmations reconstruites."""
    return {
        "claim_count": len(claims),
        "claim_types": ["direct", "derived", "relational"],
        "coverage_policy": TRACEABILITY_POLICY,
    }


def safe_presentation():
    """Renvoie des métadonnées de présentation fixes (liste autorisée), jamais copiées depuis l'entrée."""
    return copy.deepcopy(DEFAULT_PRESENTATION)


def validate_synthetic_sections(sections, tool_results):
    """
    Garantit que les sections analyses/médicaments reconstruites gardent le statut démo
    et des avertissements explicites de non-usage clinique.
    """
    if not isinstance(sections, list):
        raise TypeError("Reconstructed sections must be a list.")

    by_title = {
        section.get("title"): section
        for section in sections
        if isinstance(section, dict)
    }

    # Chaque entrée est un concept de sécurité obligatoire. Un concept peut avoir plusieurs
    # formulations françaises acceptables, car le Writer déterministe utilise
    # grammatically inflected wording (e.g. "n'ont pas été mesurées") rather
    # than the shorter token "non mesuré".
    specifications = (
        (
            "Résultats biologiques",
            "get_lab_results",
            "lab_results",
            (
                ("fictif", "fictifs", "fictives"),
                ("aucune mesure biologique réelle",),
                ("non mesur", "n'ont pas été mesur"),
                ("non utilisable",),
            ),
        ),
        (
            "Médicaments",
            "get_medications",
            "medications",
            (
                ("exemple fictif", "exemples fictifs"),
                ("pas des prescriptions",),
                ("traitement réel reste inconnu",),
                ("ne constituent ni une recommandation",),
            ),
        ),
    )

    for title, tool_name, collection, required_concepts in specifications:
        section = by_title.get(title)
        if not isinstance(section, dict):
            raise ValueError(
                f"Section protégée absente de la reconstruction : {title}."
            )

        tool_result = tool_results.get(tool_name) or {}
        synthetic_rows = _synthetic_records(tool_result, collection)
        expected_status = (
            "synthetic_demo_only" if synthetic_rows else "not_available"
        )

        if section.get("status") != expected_status:
            raise ValueError(
                f"Statut incorrect pour « {title} » : "
                f"{section.get('status')!r}; attendu {expected_status!r}."
            )

        content = section.get("content")
        if not isinstance(content, str) or not content.strip():
            raise ValueError(f"Contenu absent pour la section « {title} ».")

        if synthetic_rows:
            normalized_content = content.casefold()
            missing = [
                " / ".join(alternatives)
                for alternatives in required_concepts
                if not any(
                    phrase.casefold() in normalized_content
                    for phrase in alternatives
                )
            ]
            if missing:
                raise ValueError(
                    f"Les avertissements de sécurité sont incomplets dans "
                    f"« {title} » : {missing}."
                )


# ============================================================
# 2. RECONSTRUCTION DÉTERMINISTE
# ============================================================

def rebuild_report(original_report, tool_results):
    """
    Reconstruit le rapport V3.2 complet à partir des sorties fiables des outils.

    Aucun texte libre non vérifié, aucune affirmation, métadonnée de traçabilité
    ou réglage de présentation n'est copié depuis le rapport original.
    """
    # Vérifie que la source de l'identité du patient existe avant la reconstruction.
    patient_id = get_patient_id_from_sources(tool_results)

    sections = build_deterministic_sections(patient_id, tool_results)

    # Échec sécurisé si des données de démo perdent leur statut protégé ou leurs avertissements.
    validate_synthetic_sections(sections, tool_results)

    claims = build_claims(tool_results)

    return {
        "patient_id": patient_id,
        "title": "Synthèse des informations de santé",
        "sections": sections,
        "claims": claims,
        "traceability": build_traceability_summary(claims),
        "limitations": copy.deepcopy(DEFAULT_LIMITATIONS),
        "presentation": safe_presentation(),
        "disclaimer": DEFAULT_DISCLAIMER,
    }


# ============================================================
# 3. CORRECTOR PRINCIPAL
# ============================================================

def corrector(
    report,
    tool_results,
    verification=None,
    max_retries=MAX_RETRIES,
):
    """
    Corrige et revérifie un rapport par reconstruction déterministe.

    Propriétés de sécurité :
    - L'identifiant patient provient uniquement de patient_lookup.
    - Les sections et affirmations sont reconstruites à partir des sorties fiables des outils.
    - Le texte et les affirmations d'origine non vérifiés ne sont jamais réutilisés.
    - Les métadonnées de traçabilité sont reconstruites à partir des affirmations reconstruites.
    - Un rapport corrigé n'est renvoyé comme réussi qu'après approbation du Verifier.
    - Une correction échouée ne doit pas être exportée.

    max_retries est conservé pour la compatibilité avec le graphe/l'API existants.
    Une seule passe de reconstruction déterministe suffit, car l'opération
    est idempotente pour un ensemble fixe de résultats d'outils.
    """
    print("\n========== CORRECTOR AGENT V3.2 ==========")

    if not isinstance(max_retries, int) or isinstance(max_retries, bool) or max_retries < 1:
        raise ValueError("max_retries must be a positive integer.")

    original_report = report_to_dict(report)

    # Un rapport modifié par le médecin n'est pas éligible à une reconstruction
    # déterministe automatique : cela effacerait silencieusement la formulation
    # demandée par le médecin. On le conserve tel quel et on exige une relecture manuelle.
    if isinstance(original_report.get("revision_metadata"), dict):
        current_verification = get_verification_data(verification or {})
        return {
            "status": "physician_revision_requires_review",
            "message": (
                "The physician-revised report was not overwritten. Its verification "
                "did not pass; manual review or a new physician revision is required."
            ),
            "report": original_report,
            "verification": current_verification,
            "attempts": 0,
            "history": [{
                "method": "fail_closed_preserve_physician_revision",
                "status": "manual_review_required",
            }],
        }

    if not isinstance(tool_results, dict):
        raise TypeError("tool_results must be a dictionary.")

    if verification is None:
        verification = verifier(original_report, tool_results)

    initial_verification = get_verification_data(verification)
    initial_status = initial_verification.get("status", "unknown")
    print("[Corrector] Initial verification:", initial_status)

    if initial_status == "valid":
        return {
            "status": "success",
            "message": "The report is already valid; no correction was needed.",
            "report": original_report,
            "verification": initial_verification,
            "attempts": 0,
            "history": [],
        }

    if initial_status != "invalid":
        return {
            "status": "correction_error",
            "message": (
                "Correction was not started because the initial verification "
                "status is missing or not safely interpretable."
            ),
            "report": original_report,
            "verification": initial_verification,
            "attempts": 0,
            "history": [],
        }

    history = []
    print("[Corrector] Rebuilding report from trusted source data...")

    try:
        corrected_report = rebuild_report(
            original_report=original_report,
            tool_results=tool_results,
        )
    except Exception as error:
        print("[Corrector] Reconstruction failed:", repr(error))
        history.append({
            "attempt": 1,
            "previous_status": initial_status,
            "new_status": "correction_error",
            "error": str(error),
        })
        return {
            "status": "correction_error",
            "message": f"Deterministic reconstruction failed: {error}",
            "report": original_report,
            "verification": initial_verification,
            "attempts": 1,
            "history": history,
        }

    print("[Corrector] Re-verifying reconstructed report...")
    new_verification_result = verifier(corrected_report, tool_results)
    new_verification = get_verification_data(new_verification_result)
    new_status = new_verification.get("status", "unknown")

    findings_before = initial_verification.get("findings", [])
    findings_after = new_verification.get("findings", [])

    history.append({
        "attempt": 1,
        "previous_status": initial_status,
        "new_status": new_status,
        "findings_before": len(findings_before) if isinstance(findings_before, list) else None,
        "findings_after": len(findings_after) if isinstance(findings_after, list) else None,
        "method": "deterministic_reconstruction",
    })

    if (
        isinstance(new_verification_result, dict)
        and new_verification_result.get("status") == "success"
        and new_status == "valid"
    ):
        print("[Corrector] Report successfully rebuilt and verified.")
        return {
            "status": "success",
            "message": "The report was rebuilt from source data and passed verification.",
            "report": corrected_report,
            "verification": new_verification,
            "attempts": 1,
            "history": history,
        }

    print("[Corrector] Reconstructed report still requires review.")
    return {
        "status": "needs_review",
        "message": (
            "The report could not pass verification after deterministic "
            "reconstruction. Physician review is required; export must remain blocked."
        ),
        "report": corrected_report,
        "verification": new_verification,
        "attempts": 1,
        "history": history,
    }


# ============================================================
# 4. TESTS D'INTÉGRATION MANUELS
# ============================================================

if __name__ == "__main__":
    from src.tools.patient_lookup import patient_lookup
    from src.tools.get_history import get_history
    from src.tools.get_lab_results import get_lab_results
    from src.tools.get_medications import get_medications
    from src.tools.data_analysis import data_analysis
    from src.tools.validate_data import validate_data
    from src.agents.writer import writer

    print("\n========== CORRECTOR TEST V3.2 ==========")

    patient_id = "1"

    print("\n[1/6] Retrieving patient data...")
    tool_results = {
        "patient_lookup": patient_lookup(patient_id),
        "get_history": get_history(patient_id),
        "get_lab_results": get_lab_results(patient_id),
        "get_medications": get_medications(patient_id),
        "data_analysis": data_analysis(patient_id),
        "validate_data": validate_data(patient_id),
    }

    if tool_results["patient_lookup"].get("status") != "success":
        raise SystemExit("Patient lookup failed; stopping test.")

    print("\n[2/6] Generating a valid Writer report...")
    writer_result = writer(
        patient_id=patient_id,
        objective=(
            "Prepare a health summary using reported conditions "
            "and available descriptive indicators."
        ),
        tool_results=tool_results,
    )

    if writer_result.get("status") != "success":
        raise SystemExit(f"Writer failed: {writer_result.get('message')}")

    original_report = writer_result["report"]

    print("\n[3/6] Verifying the original report...")
    original_verification = verifier(original_report, tool_results)
    if get_verification_status(original_verification) != "valid":
        raise SystemExit("Writer report did not pass the initial verification.")

    print("\n[4/6] Corrupting report content and metadata...")
    corrupted_report = copy.deepcopy(original_report)
    corrupted_report["sections"][1]["content"] += (
        "\nUnsupported statement: patient has cancer."
    )
    corrupted_report["claims"][0]["text"] = "Patient identifier: 999."
    corrupted_report["traceability"]["claim_count"] = -1
    corrupted_report["presentation"] = {
        "detail_level": "invented",
        "organization": "unknown",
        "structure": "unknown",
        "chronology": "invented",
    }

    initial_verification = verifier(corrupted_report, tool_results)
    initial_status = get_verification_status(initial_verification)
    print("[Corrector] Corrupted report status:", initial_status)

    if initial_status != "invalid":
        raise SystemExit("Negative test failed: corrupted report was not rejected.")

    print("\n[5/6] Running deterministic correction...")
    result = corrector(
        report=corrupted_report,
        tool_results=tool_results,
        verification=initial_verification,
        max_retries=MAX_RETRIES,
    )

    print("\n[6/6] Correction result:")
    print(json.dumps(result, indent=4, ensure_ascii=False, default=str))

    final_status = result.get("verification", {}).get("status")
    if result.get("status") != "success" or final_status != "valid":
        raise SystemExit("Corrector failed to produce a valid report.")

    # Vérifie que la reconstruction n'a pas conservé les métadonnées de présentation altérées.
    if result["report"].get("presentation") != DEFAULT_PRESENTATION:
        raise SystemExit("Corrector retained unsafe presentation metadata.")

    if result["report"].get("traceability", {}).get("claim_count") != len(
        result["report"].get("claims", [])
    ):
        raise SystemExit("Corrector produced an inconsistent traceability summary.")

    print("\n========== CORRECTOR TEST PASSED ==========")
    print("Rapport corrompu rejeté :", initial_status == "invalid")
    print("Rapport corrigé accepté :", final_status == "valid")
    print("Résumé de traçabilité reconstruit : True")
    print("Métadonnées de présentation réinitialisées aux valeurs sûres : True")
    print("Tentatives de correction :", result.get("attempts"))
