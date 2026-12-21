import inspect
import hashlib
from typing import Any

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import interrupt

from src.orchestrator.state import MedAssistState
from src.agents.planner import planner
from src.agents.writer import writer, revise_report_with_physician_feedback
from src.agents.verifier import verifier
from src.agents.corrector import corrector

from src.tools.patient_lookup import patient_lookup
from src.tools.get_history import get_history
from src.tools.get_lab_results import get_lab_results
from src.tools.get_medications import get_medications
from src.tools.data_analysis import data_analysis
from src.tools.validate_data import validate_data
from src.tools.export_report import export_report

from src.config import MAX_RETRIES


# ============================================================
# 1. REGISTRE DES OUTILS
# ============================================================

PATIENT_TOOL_REGISTRY = {
    "patient_lookup": patient_lookup,
    "get_history": get_history,
    "get_lab_results": get_lab_results,
    "get_medications": get_medications,
    "data_analysis": data_analysis,
    "validate_data": validate_data,
}

# L'export ne fait volontairement pas partie du registre d'exécution Planner/outils.
# Il a son propre nœud et n'est accessible qu'après validation médicale.

# Le Writer construit un rapport complet à partir des six outils de données patient.
# Ces outils sont en lecture seule ; le workflow impose leur exécution même si
# le Planner en propose un sous-ensemble plus petit.
REQUIRED_PATIENT_TOOLS = tuple(PATIENT_TOOL_REGISTRY.keys())


# ============================================================
# 2. HELPERS
# ============================================================

def add_message(state: MedAssistState, message: str) -> list[str]:
    return list(state.get("messages", [])) + [message]


def normalize_patient_id(patient_id: Any) -> str | None:
    if patient_id is None:
        return None
    value = str(patient_id).strip()
    return value or None


def extract_plan(planner_result: dict) -> dict:
    if not isinstance(planner_result, dict):
        raise ValueError("Planner returned an invalid result.")

    plan = planner_result.get("plan", planner_result)
    if hasattr(plan, "model_dump"):
        plan = plan.model_dump()

    if not isinstance(plan, dict):
        raise ValueError("Planner did not return a valid plan.")

    return plan


def get_verification_status(result: dict) -> str:
    if not isinstance(result, dict):
        return "unknown"

    nested = result.get("verification")
    if isinstance(nested, dict):
        return nested.get("status", "unknown")

    return result.get("status", "unknown")


def call_export_tool(report: dict) -> Any:
    """
    S'adapte à la signature de export_report en ne fournissant explicitement
    physician_approved=True que depuis le nœud d'export protégé.
    """
    signature = inspect.signature(export_report)
    parameters = signature.parameters

    report_names = ("report", "report_data", "medical_report", "data")
    approval_names = ("physician_approved", "approved")

    report_parameter = next(
        (name for name in report_names if name in parameters),
        None,
    )
    approval_parameter = next(
        (name for name in approval_names if name in parameters),
        None,
    )

    kwargs = {}

    if report_parameter:
        kwargs[report_parameter] = report
    else:
        required = [
            parameter
            for parameter in parameters.values()
            if parameter.default is inspect.Parameter.empty
            and parameter.kind in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
            )
        ]
        if not required:
            raise TypeError("Cannot identify export_report's report argument.")
        kwargs[required[0].name] = report

    if approval_parameter:
        kwargs[approval_parameter] = True
    else:
        # Échec sécurisé : l'outil d'export doit exposer un argument d'approbation.
        raise TypeError(
            "export_report must accept physician_approved or approved."
        )

    return export_report(**kwargs)



# ============================================================
# 2B. IDENTITÉ FICTIVE DE DÉMONSTRATION
# ============================================================

_FEMALE_FIRST_NAMES = [
    "Élise", "Camille", "Sofia", "Léa", "Inès",
    "Manon", "Clara", "Nora", "Jade", "Sarah",
]
_MALE_FIRST_NAMES = [
    "Hugo", "Gabriel", "Adam", "Lucas", "Noah",
    "Louis", "Ethan", "Arthur", "Sami", "Nathan",
]
_NEUTRAL_FIRST_NAMES = [
    "Camille", "Sacha", "Alex", "Charlie", "Noa",
]
_FAMILY_NAMES = [
    "Martin", "Bernard", "Dubois", "Thomas", "Robert",
    "Richard", "Petit", "Durand", "Leroy", "Moreau",
    "Simon", "Laurent", "Michel", "Garcia", "David",
]


def generate_fictitious_identity(patient_id: str, sex=None) -> dict:
    """
    Renvoie une identité stable, réservée à la démonstration.
    Le nom est généré à partir de PatientID et ne correspond jamais à un vrai patient.
    """
    patient_key = str(patient_id).strip()
    if not patient_key:
        raise ValueError("PatientID is required to generate a display identity.")

    digest = hashlib.sha256(
        f"medassist-demo-identity:{patient_key}".encode("utf-8")
    ).digest()

    normalized_sex = str(sex or "").strip().lower()
    if normalized_sex in {"female", "f", "woman", "femme", "2"}:
        first_names = _FEMALE_FIRST_NAMES
    elif normalized_sex in {"male", "m", "man", "homme", "1"}:
        first_names = _MALE_FIRST_NAMES
    else:
        first_names = _NEUTRAL_FIRST_NAMES

    first_name = first_names[digest[0] % len(first_names)]
    family_name = _FAMILY_NAMES[digest[1] % len(_FAMILY_NAMES)]
    # Le code court déterministe distingue les patients qui reçoivent
    # la même combinaison prénom/nom générée.
    display_code = digest[2:7].hex().upper()

    return {
        "full_name": f"{first_name} {family_name} (D-{display_code})",
        "is_fictitious": True,
        "display_code": display_code,
        "generation_method": "sha256_patient_id_demo_only",
    }


def attach_fictitious_identity(patient_id: str, tool_results: dict) -> dict:
    """Copie les résultats des outils et ajoute une identité fictive stable pour l'affichage."""
    enriched = dict(tool_results)
    lookup = dict(enriched.get("patient_lookup") or {})
    patient = lookup.get("patient") or {}

    sex = patient.get("Sex")
    if sex is None:
        analysis = enriched.get("data_analysis") or {}
        analysis_data = analysis.get("analysis") or {}
        general = analysis_data.get("general_information") or {}
        sex = general.get("sex")

    lookup["patient_identity"] = generate_fictitious_identity(patient_id, sex)
    enriched["patient_lookup"] = lookup
    return enriched


# ============================================================
# 3. NŒUD PLANNER
# ============================================================

def planner_node(state: MedAssistState) -> dict:
    print("\n========== PLANNER NODE ==========")

    try:
        user_request = state.get("user_request", "")
        if not isinstance(user_request, str) or not user_request.strip():
            raise ValueError("The physician request is empty.")

        planner_result = planner(user_request)

        if planner_result.get("status") != "success":
            raise ValueError(
                planner_result.get("message", "Planner execution failed.")
            )

        plan = extract_plan(planner_result)
        patient_id = normalize_patient_id(plan.get("patient_id"))
        requires_patient = plan.get("requires_patient", False) is True
        requires_clarification = (
            plan.get("requires_clarification", False) is True
        )

        # Une demande concernant un patient ne peut pas continuer sans identifiant explicite.
        if requires_patient and patient_id is None:
            requires_clarification = True

        # Une demande qui ne concerne pas un patient n'est pas une demande de clarification.
        # Ce graphe est le workflow du dossier patient ; il se termine sans
        # lancer les outils patient pour les questions générales.
        if not requires_patient:
            return {
                "plan": plan,
                "planner_status": "success",
                "planner_message": planner_result.get("message", ""),
                "patient_id": None,
                "requires_clarification": False,
                "final_status": "no_patient_action",
                "messages": add_message(
                    state,
                    "The request does not require access to an individual patient record.",
                ),
            }

        if requires_clarification:
            return {
                "plan": plan,
                "planner_status": "success",
                "planner_message": planner_result.get("message", ""),
                "patient_id": None,
                "requires_clarification": True,
                "final_status": "needs_clarification",
                "messages": add_message(
                    state,
                    "Planner requires an explicit PatientID before execution.",
                ),
            }

        selected_tools = plan.get("tools_to_call", [])
        if not isinstance(selected_tools, list) or not selected_tools:
            raise ValueError("Planner returned no tools for a patient-specific request.")

        # Valide les noms d'outils avant que le graphe atteigne le nœud d'exécution.
        unknown = [
            name for name in selected_tools
            if name not in PATIENT_TOOL_REGISTRY
        ]
        if unknown:
            raise ValueError(f"Planner selected unauthorized tools: {unknown}")

        if "patient_lookup" not in selected_tools:
            selected_tools.insert(0, "patient_lookup")
        else:
            selected_tools.remove("patient_lookup")
            selected_tools.insert(0, "patient_lookup")

        plan["tools_to_call"] = list(dict.fromkeys(selected_tools))

        return {
            "plan": plan,
            "planner_status": "success",
            "planner_message": planner_result.get("message", ""),
            "patient_id": patient_id,
            "requires_clarification": False,
            "messages": add_message(
                state,
                "Planner successfully generated the execution plan.",
            ),
        }

    except Exception as error:
        print("[Planner] Error:", error)
        return {
            "planner_status": "error",
            "error": str(error),
            "final_status": "error",
            "messages": add_message(state, f"Planner error: {error}"),
        }


# ============================================================
# 4. NŒUD D'EXÉCUTION DES OUTILS
# ============================================================

def tools_node(state: MedAssistState) -> dict:
    print("\n========== TOOLS NODE ==========")

    # Conserve les résultats partiels pour qu'un échec reste traçable dans l'état final.
    tool_results: dict[str, Any] = {}
    executed_tools: list[str] = []
    tool_errors: list[str] = []

    try:
        plan = state.get("plan", {})
        patient_id = normalize_patient_id(state.get("patient_id"))

        if patient_id is None:
            raise ValueError("A PatientID is required before tool execution.")

        selected_tools = plan.get("tools_to_call", [])
        if not isinstance(selected_tools, list) or not selected_tools:
            raise ValueError("No tools were selected for execution.")

        # Échec sécurisé : aucun outil inconnu et aucun export ne peut s'exécuter ici.
        unauthorized = [
            name for name in selected_tools
            if name not in PATIENT_TOOL_REGISTRY
        ]
        if unauthorized:
            raise ValueError(f"Unauthorized tools requested: {unauthorized}")

        # Impose la collecte complète des données (lecture seule) indépendamment de
        # la sortie du Planner. Cela évite qu'un plan d'outils partiel produise un
        # rapport qui omettrait silencieusement l'historique, les analyses ou les médicaments disponibles.
        selected_tools = list(dict.fromkeys(selected_tools))
        for required_tool in REQUIRED_PATIENT_TOOLS:
            if required_tool not in selected_tools:
                selected_tools.append(required_tool)

        # La recherche du patient doit toujours être en premier.
        selected_tools.remove("patient_lookup")
        selected_tools.insert(0, "patient_lookup")

        for tool_name in selected_tools:
            print(f"[Tools] Executing {tool_name}...")
            result = PATIENT_TOOL_REGISTRY[tool_name](patient_id)

            if not isinstance(result, dict):
                raise TypeError(f"{tool_name} did not return a dictionary.")

            tool_results[tool_name] = result
            executed_tools.append(tool_name)

            if tool_name == "patient_lookup" and result.get("status") != "success":
                raise ValueError(
                    "Patient lookup failed; stopping before any other patient tool."
                )

            # not_available est un résultat valide pour les analyses/médicaments dans ce
            # dataset. On le conserve ; ce n'est pas un résultat négatif.
            if result.get("status") in {"error", "database_error"}:
                error_message = (
                    f"{tool_name}: "
                    f"{result.get('message', result.get('status'))}"
                )
                tool_errors.append(error_message)
                # Le Writer ne doit pas produire de rapport à partir d'une étape critique
                # de récupération ou d'analyse qui a échoué.
                raise RuntimeError(error_message)

        # Remplit les champs pratiques tout en gardant tool_results comme référence.
        return {
            "tool_results": tool_results,
            "executed_tools": executed_tools,
            "tool_errors": tool_errors,
            "patient_data": tool_results.get("patient_lookup"),
            "history": tool_results.get("get_history"),
            "lab_results": tool_results.get("get_lab_results"),
            "medications": tool_results.get("get_medications"),
            "analysis": tool_results.get("data_analysis"),
            "data_validation": tool_results.get("validate_data"),
            "messages": add_message(
                state,
                "Selected patient tools executed; unavailable data is preserved as unavailable.",
            ),
        }

    except Exception as error:
        print("[Tools] Error:", error)
        if not tool_errors or tool_errors[-1] != str(error):
            tool_errors.append(str(error))
        return {
            "tool_results": tool_results,
            "executed_tools": executed_tools,
            "tool_errors": list(state.get("tool_errors", [])) + tool_errors,
            "patient_data": tool_results.get("patient_lookup"),
            "history": tool_results.get("get_history"),
            "lab_results": tool_results.get("get_lab_results"),
            "medications": tool_results.get("get_medications"),
            "analysis": tool_results.get("data_analysis"),
            "data_validation": tool_results.get("validate_data"),
            "error": str(error),
            "final_status": "error",
            "messages": add_message(state, f"Erreur d'exécution des outils : {error}"),
        }


# ============================================================
# 5. NŒUD WRITER
# ============================================================

def writer_node(state: MedAssistState) -> dict:
    print("\n========== WRITER NODE ==========")

    try:
        patient_id = state.get("patient_id")
        tool_results = state.get("tool_results", {})
        plan = state.get("plan", {})

        if not patient_id or not tool_results.get("patient_lookup"):
            raise ValueError("Writer requires a successfully retrieved patient.")

        tool_results = attach_fictitious_identity(str(patient_id), tool_results)
        display_identity = (
            tool_results.get("patient_lookup", {})
            .get("patient_identity", {})
            .get("full_name", "non renseignée")
        )
        print(f"[Graph] Fictitious display identity: {display_identity}")

        writer_result = writer(
            patient_id=str(patient_id),
            objective=plan.get(
                "objective",
                "Prepare a structured medical information summary.",
            ),
            tool_results=tool_results,
        )

        if writer_result.get("status") != "success":
            raise ValueError(writer_result.get("message", "Writer failed."))

        report = writer_result.get("report")
        if not isinstance(report, dict):
            raise ValueError("Writer did not return a dictionary report.")

        # Identité de démonstration choisie dans l'interface : elle prévaut
        # sur toute identité générée automatiquement par les outils.
        identity = state.get("patient_identity") or {}
        selected_name = (
            state.get("patient_name")
            or (identity.get("full_name") if isinstance(identity, dict) else None)
        )
        if selected_name:
            report["patient_name"] = selected_name
        if isinstance(identity, dict) and identity:
            report["patient_identity"] = identity

        return {
            "report": report,
            "claims": report.get("claims", []),
            "writer_status": "success",
            "tool_results": tool_results,
            "messages": add_message(
                state,
                f"Writer generated the report with fictitious display identity: {display_identity}.",
            ),
        }

    except Exception as error:
        print("[Writer] Error:", error)
        return {
            "writer_status": "error",
            "error": str(error),
            "final_status": "error",
            "messages": add_message(state, f"Writer error: {error}"),
        }


# ============================================================
# 6. NŒUD VERIFIER
# ============================================================

def verifier_node(state: MedAssistState) -> dict:
    print("\n========== VERIFIER NODE ==========")

    try:
        report = state.get("report")
        tool_results = state.get("tool_results", {})

        if not isinstance(report, dict):
            raise ValueError("No report is available for verification.")

        result = verifier(report, tool_results)
        status = get_verification_status(result)

        verification = result.get("verification", result)
        if not isinstance(verification, dict):
            raise ValueError("Verifier returned an invalid verification object.")

        if status not in {"valid", "invalid"}:
            raise ValueError(
                f"Unexpected verification status: {status!r}. "
                "Only 'valid' or 'invalid' is accepted."
            )

        is_physician_revision = isinstance(
            (state.get("report") or {}).get("revision_metadata"), dict
        )
        return {
            "verification": verification,
            "verification_status": status,
            "verifier_status": "success",
            "final_status": (
                "needs_review"
                if is_physician_revision and status != "valid"
                else state.get("final_status")
            ),
            "correction_feedback": [
                str(item) for item in verification.get("findings", [])
            ],
            "messages": add_message(
                state,
                (
                    "Physician revision failed verification; draft remains blocked."
                    if is_physician_revision and status != "valid"
                    else f"Verifier completed with status: {status}."
                ),
            ),
        }

    except Exception as error:
        print("[Verifier] Error:", error)
        return {
            "verifier_status": "error",
            "error": str(error),
            "final_status": "error",
            "messages": add_message(state, f"Verifier error: {error}"),
        }


# ============================================================
# 7. NŒUD CORRECTOR
# ============================================================

def corrector_node(state: MedAssistState) -> dict:
    print("\n========== CORRECTOR NODE ==========")

    try:
        result = corrector(
            report=state.get("report"),
            tool_results=state.get("tool_results", {}),
            verification=state.get("verification", {}),
            max_retries=state.get("max_retries", MAX_RETRIES),
        )

        corrected_report = result.get("report")
        corrected_verification = result.get("verification", {})
        status = get_verification_status(corrected_verification)

        if not isinstance(corrected_report, dict):
            raise ValueError("Corrector did not return a valid report.")
        if status not in {"valid", "invalid"}:
            raise ValueError(
                f"Corrector returned an unexpected verification status: {status!r}."
            )

        # Le Corrector reconstruit parfois le rapport depuis les données
        # médicales et peut donc perdre les métadonnées d'identité d'affichage.
        # Restaurer l'identité depuis l'état de la session ou le rapport source.
        previous_report = state.get("report") or {}
        identity = (
            state.get("patient_identity")
            or corrected_report.get("patient_identity")
            or previous_report.get("patient_identity")
            or {}
        )
        selected_name = (
            state.get("patient_name")
            or (identity.get("full_name") if isinstance(identity, dict) else None)
            or corrected_report.get("patient_name")
            or previous_report.get("patient_name")
        )
        if selected_name:
            corrected_report["patient_name"] = selected_name
        if isinstance(identity, dict) and identity:
            corrected_report["patient_identity"] = identity

        correction_history = list(state.get("correction_history", []))
        correction_history.extend(result.get("history", []))

        corrector_result_status = result.get("status", "unknown")
        correction_succeeded = (
            corrector_result_status == "success" and status == "valid"
        )

        return {
            "report": corrected_report,
            "claims": corrected_report.get("claims", []),
            "verification": corrected_verification,
            "verification_status": status,
            "correction_attempts": (
                state.get("correction_attempts", 0)
                + result.get("attempts", 0)
            ),
            "correction_history": correction_history,
            "corrector_status": corrector_result_status,
            "final_status": (
                "corrected" if correction_succeeded else "needs_review"
            ),
            "messages": add_message(
                state,
                f"Corrector completed: {result.get('message', result.get('status'))}",
            ),
        }

    except Exception as error:
        print("[Corrector] Error:", error)
        return {
            "corrector_status": "error",
            "error": str(error),
            "final_status": "error",
            "messages": add_message(state, f"Corrector error: {error}"),
        }


# ============================================================
# 8. RELECTURE MÉDICALE / HUMAIN DANS LA BOUCLE
# ============================================================


def physician_review_node(state: MedAssistState) -> dict:
    print("\n========== PHYSICIAN REVIEW ==========")

    # 1. Vérifier que le rapport est valide
    if get_verification_status(state.get("verification", {})) != "valid":
        return {
            "physician_approved": False,
            "physician_feedback": None,
            # Conserve le budget de révisions du médecin et l'historique d'audit.
            "physician_revision_requested": False,
            "final_status": "needs_review",
            "export_status": "blocked",
            "export_result": None,
            "messages": add_message(
                state,
                "Approval blocked because the report is not verified.",
            ),
        }

    # 2. Suspendre le workflow pour demander une décision humaine
    decision = interrupt({
        "type": "physician_approval",
        "message": (
            "Review the report. Explicit approval is required before PDF export."
        ),
        "patient_id": state.get("patient_id"),
        "report": state.get("report"),
        "verification": state.get("verification"),
    })

    # 3. Interpréter la décision
    if isinstance(decision, bool):
        approved = decision
        feedback = None
        request_revision = False

    elif isinstance(decision, dict):
        approved = decision.get("approved") is True
        feedback = decision.get("feedback")
        request_revision = decision.get("request_revision") is True

    else:
        approved = False
        feedback = None
        request_revision = False

    # Révision éditoriale demandée par le médecin ; distincte des tentatives techniques du Corrector.
    if request_revision:
        count = int(state.get("physician_revision_count", 0))
        maximum = int(state.get("max_physician_revisions", 3))
        if count >= maximum:
            return {
                "physician_approved": False,
                "physician_revision_requested": False,
                "physician_feedback": feedback,
                "final_status": "rejected",
                "export_status": "blocked_revision_limit",
                "export_result": None,
                "error": "Limite de trois révisions médicales atteinte. Export PDF bloqué.",
                "messages": add_message(state, "Fourth physician revision request refused; PDF export blocked."),
            }
        if not isinstance(feedback, str) or not feedback.strip():
            return {
                "physician_approved": False,
                "physician_revision_requested": False,
                "final_status": "needs_review",
                "messages": add_message(state, "A physician revision requires a non-empty comment."),
            }
        return {
            "physician_approved": None,
            "physician_revision_requested": True,
            "physician_feedback": feedback.strip(),
            "physician_revision_count": count + 1,
            "final_status": "revision_requested",
            "export_status": "not_exported",
            "export_result": None,
            "messages": add_message(state, f"Physician revision request {count + 1}/{maximum} recorded."),
        }

    # 4. Cas : approbation
    if approved:
        return {
            "physician_approved": True,
            "physician_feedback": feedback,
            "final_status": "approved",
            "export_status": (
                "pending" if state.get("export_requested") is True
                else "not_requested"
            ),
            "messages": add_message(
                state,
                (
                    "Physician explicitly approved the report; PDF export is pending."
                    if state.get("export_requested") is True
                    else "Physician explicitly approved the report; no PDF export was requested."
                ),
            ),
        }

    # 5. Cas : refus
    return {
        "physician_approved": False,
        "physician_feedback": feedback,
        "final_status": "rejected",
        "export_status": "rejected",
        "export_result": None,
        "messages": add_message(
            state,
            "Physician rejected the report. PDF export blocked.",
        ),
    }



# ============================================================
# NŒUD DE RÉVISION MÉDICALE
# ============================================================

def physician_revision_node(state: MedAssistState) -> dict:
    try:
        revised = revise_report_with_physician_feedback(
            report=state.get("report") or {},
            feedback=state.get("physician_feedback") or "",
            revision_number=int(state.get("physician_revision_count", 0)),
        )
        # Réinjecter l'identité de la session après chaque révision.
        identity = state.get("patient_identity") or revised.get("patient_identity") or {}
        selected_name = (
            state.get("patient_name")
            or (identity.get("full_name") if isinstance(identity, dict) else None)
            or revised.get("patient_name")
        )
        if selected_name:
            revised["patient_name"] = selected_name
        if isinstance(identity, dict) and identity:
            revised["patient_identity"] = identity

        history = list(state.get("physician_revision_history", []))
        history.append({
            "revision_number": int(state.get("physician_revision_count", 0)),
            "feedback": state.get("physician_feedback", ""),
            "status": "generated",
        })
        return {
            "report": revised,
            "claims": revised.get("claims", []),
            "physician_revision_requested": False,
            "physician_revision_history": history,
            "physician_approved": None,
            "verification": {},
            "verification_status": "pending",
            "verifier_status": "pending",
            "writer_status": "revision_generated",
            "final_status": "revision_generated",
            "export_status": "not_exported",
            "export_result": None,
            "messages": add_message(state, "Revised draft generated; verifier must validate it."),
        }
    except Exception as error:
        return {
            "error": str(error),
            "writer_status": "revision_error",
            "final_status": "error",
            "export_status": "blocked",
            "export_result": None,
            "messages": add_message(state, f"Physician revision failed: {error}"),
        }


def route_after_revision(state: MedAssistState) -> str:
    return "end" if state.get("error") else "verifier"


# ============================================================
# 9. NŒUD D'EXPORT
# ============================================================


def export_node(state: MedAssistState) -> dict:
    print("\n========== EXPORT NODE ==========")

    # L'export doit avoir été explicitement demandé.
    if state.get("export_requested") is not True:
        return {
            "export_status": "not_requested",
            "final_status": "approved",
            "messages": add_message(state, "PDF export was not requested."),
        }

    # Première barrière de sécurité : approbation explicite du médecin.
    if state.get("physician_approved") is not True:
        return {
            "export_status": "blocked",
            "final_status": "rejected",
            "error": "Explicit physician approval is required.",
        }

    # Deuxième barrière : le rapport doit exister.
    report = state.get("report")
    if not isinstance(report, dict) or not report:
        return {
            "export_status": "blocked",
            "final_status": "error",
            "error": "No valid report is available for export.",
        }

    # Troisième barrière : relance le Verifier déterministe juste avant l'export.
    # Ne pas se fier uniquement à un résultat de vérification stocké avant la relecture médicale.
    try:
        fresh_result = verifier(report, state.get("tool_results", {}))
        fresh_status = get_verification_status(fresh_result)
        fresh_verification = (
            fresh_result.get("verification", fresh_result)
            if isinstance(fresh_result, dict) else {}
        )

        if (
            not isinstance(fresh_result, dict)
            or fresh_result.get("status") != "success"
            or fresh_status != "valid"
        ):
            return {
                "verification": fresh_verification,
                "verification_status": fresh_status,
                "export_status": "blocked",
                "final_status": "needs_review",
                "error": "Fresh verification failed; PDF export is blocked.",
                "messages": add_message(
                    state,
                    "Export blocked because the final verification did not pass.",
                ),
            }

    except Exception as error:
        return {
            "export_status": "blocked",
            "final_status": "error",
            "error": f"Final verification failed: {error}",
            "messages": add_message(
                state,
                "Export blocked because final verification raised an error.",
            ),
        }

    # Quatrième barrière : seul le nœud protégé fournit physician_approved=True.
    try:
        result = call_export_tool(report)

        # Échec sécurisé : l'outil d'export doit confirmer explicitement le succès.
        if not isinstance(result, dict) or result.get("status") != "success":
            return {
                "verification": fresh_verification,
                "verification_status": fresh_status,
                "export_result": result if isinstance(result, dict) else None,
                "export_status": "error",
                "final_status": "error",
                "error": (
                    result.get("message", "PDF export was not confirmed.")
                    if isinstance(result, dict)
                    else "Invalid response from export_report."
                ),
                "messages": add_message(
                    state,
                    "PDF export failed or was not confirmed.",
                ),
            }

        return {
            "verification": fresh_verification,
            "verification_status": fresh_status,
            "export_result": result,
            "export_status": "success",
            "final_status": "completed",
            "messages": add_message(state, "PDF export completed."),
        }

    except Exception as error:
        print("[Export] Error:", error)
        return {
            "export_status": "error",
            "final_status": "error",
            "error": str(error),
            "messages": add_message(state, f"Export error: {error}"),
        }



# ============================================================
# 10. ROUTING
# ============================================================

def route_after_planner(state: MedAssistState) -> str:
    if state.get("error"):
        return "end"
    if state.get("requires_clarification"):
        return "end"
    if state.get("final_status") == "no_patient_action":
        return "end"
    return "tools"


def route_after_tools(state: MedAssistState) -> str:
    return "end" if state.get("error") else "writer"


def route_after_writer(state: MedAssistState) -> str:
    return "end" if state.get("error") else "verifier"


def route_after_verifier(state: MedAssistState) -> str:
    if state.get("error"):
        return "end"

    status = get_verification_status(state.get("verification", {}))
    if status == "valid":
        return "physician_review"
    if status == "invalid":
        return "corrector"
    # Repli défensif : un état inconnu ne doit jamais atteindre la validation médicale.
    return "end"


def route_after_corrector(state: MedAssistState) -> str:
    if state.get("error"):
        return "end"
    if (
        state.get("corrector_status") == "success"
        and get_verification_status(state.get("verification", {})) == "valid"
    ):
        return "physician_review"
    return "end"


def route_after_physician_review(state: MedAssistState) -> str:
    if state.get("physician_revision_requested") is True:
        return "physician_revision"
    if state.get("physician_approved") is not True:
        return "end"
    return "export" if state.get("export_requested") is True else "end"


# ============================================================
# 11. CONSTRUCTION DU GRAPHE
# ============================================================

def build_graph(checkpointer=None):
    workflow = StateGraph(MedAssistState)

    workflow.add_node("planner", planner_node)
    workflow.add_node("tools", tools_node)
    workflow.add_node("writer", writer_node)
    workflow.add_node("verifier", verifier_node)
    workflow.add_node("corrector", corrector_node)
    workflow.add_node("physician_review", physician_review_node)
    workflow.add_node("physician_revision", physician_revision_node)
    workflow.add_node("export", export_node)

    workflow.add_edge(START, "planner")

    workflow.add_conditional_edges(
        "planner",
        route_after_planner,
        {"tools": "tools", "end": END},
    )
    workflow.add_conditional_edges(
        "tools",
        route_after_tools,
        {"writer": "writer", "end": END},
    )
    workflow.add_conditional_edges(
        "writer",
        route_after_writer,
        {"verifier": "verifier", "end": END},
    )
    workflow.add_conditional_edges(
        "verifier",
        route_after_verifier,
        {
            "physician_review": "physician_review",
            "corrector": "corrector",
            "end": END,
        },
    )
    workflow.add_conditional_edges(
        "corrector",
        route_after_corrector,
        {"physician_review": "physician_review", "end": END},
    )
    workflow.add_conditional_edges(
        "physician_review",
        route_after_physician_review,
        {"export": "export", "physician_revision": "physician_revision", "end": END},
    )
    workflow.add_conditional_edges(
        "physician_revision", route_after_revision,
        {"verifier": "verifier", "end": END},
    )
    workflow.add_edge("export", END)

    if checkpointer is None:
        checkpointer = MemorySaver()

    return workflow.compile(checkpointer=checkpointer)


# ============================================================
# 12. ÉTAT INITIAL
# ============================================================

def create_initial_state(
    user_request: str,
    export_requested: bool = False,
) -> MedAssistState:
    if not isinstance(export_requested, bool):
        raise TypeError("export_requested must be a boolean.")

    return {
        "user_request": user_request,
        "plan": {},
        "planner_status": "pending",
        "planner_message": "",
        "patient_id": None,
        "requires_clarification": False,
        "tool_results": {},
        "executed_tools": [],
        "tool_errors": [],
        "patient_data": None,
        "history": None,
        "lab_results": None,
        "medications": None,
        "analysis": None,
        "data_validation": None,
        "report": {},
        "claims": [],
        "writer_status": "pending",
        "verification": {},
        "verification_status": "pending",
        "correction_feedback": [],
        "verifier_status": "pending",
        "correction_attempts": 0,
        "max_retries": MAX_RETRIES,
        "correction_history": [],
        "corrector_status": "pending",
        "physician_approved": None,
        "physician_feedback": None,
        "physician_revision_requested": False,
        "physician_revision_count": 0,
        "max_physician_revisions": 3,
        "physician_revision_history": [],
        "export_requested": export_requested,
        "export_result": None,
        "export_status": "pending",
        "messages": [],
        "error": None,
        "final_status": "running",
    }


# ============================================================
# 13. VÉRIFICATION DE BASE DU GRAPHE
# ============================================================

if __name__ == "__main__":
    print("\n========== MEDASSIST LANGGRAPH TEST ==========")

    app = build_graph()
    config = {
        "configurable": {
            "thread_id": "medassist-test-001",
        }
    }

    initial_state = create_initial_state(
        "Prepare a health summary for patient 1 including "
        "reported conditions and available indicators.",
        export_requested=True,
    )

    print("\n[Graph] Starting workflow...")
    result = app.invoke(initial_state, config=config)

    print("\n========== GRAPH RESULT ==========")
    print("Statut final :", result.get("final_status"))
    print("Patient ID:", result.get("patient_id"))
    print("Verification:", get_verification_status(result.get("verification", {})))
    print("Outils exécutés :", result.get("executed_tools", []))

    for message in result.get("messages", []):
        print("-", message)

    snapshot = app.get_state(config)
    if snapshot.tasks:
        for task in snapshot.tasks:
            if task.interrupts:
                print("\n[Graph] Waiting for physician approval.")
                print(task.interrupts[0].value)
