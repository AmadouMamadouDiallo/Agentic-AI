import json
import re
from typing import Optional, Any

from pydantic import BaseModel, Field, ValidationError, ConfigDict

from src.llm import llm


# ============================================================
# OUTILS AUTORISÉS
# ============================================================

AVAILABLE_TOOLS = {
    "patient_lookup",
    "get_history",
    "get_lab_results",
    "get_medications",
    "data_analysis",
    "validate_data",
    "export_report",
}

PATIENT_TOOLS = {
    "patient_lookup",
    "get_history",
    "get_lab_results",
    "get_medications",
    "data_analysis",
    "validate_data",
}

# Les demandes contenant l'une de ces expressions nécessitent normalement
# l'accès au dossier d'un patient précis.
PATIENT_REQUEST_PATTERNS = [
    r"\bpatient\b",
    r"\bpatient\s*(?:id|identifier)\b",
    r"\bmedical record\b",
    r"\bhealth record\b",
    r"\bclinical summary\b",
    r"\bhealth summary\b",
    r"\bpatient summary\b",
    r"\bdossier patient\b",
    r"\bpatient[e]?\b",
    r"\brésumé médical\b",
    r"\brésumé de santé\b",
    r"\bdossier médical\b",
]

# N'extrait que les identifiants explicitement associés à un patient dans
# la demande du médecin. Ne pas accepter un identifiant inventé par le LLM.
PATIENT_ID_PATTERNS = [
    r"\bpatient\s*(?:id|identifier)\s*[:#]?\s*([A-Za-z0-9_-]+)\b",
    r"\bpatient\s*#\s*([A-Za-z0-9_-]+)\b",
    r"\bpatient\s+([A-Za-z0-9_-]+)\b",
    r"\bID\s*(?:patient)?\s*[:#]?\s*([A-Za-z0-9_-]+)\b",
    r"\bidentifiant\s+(?:du\s+)?patient\s*[:#]?\s*([A-Za-z0-9_-]+)\b",
]


# ============================================================
# STRUCTURE DE SORTIE DU PLANNER
# ============================================================

class PlannerPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    patient_id: Optional[str] = Field(
        default=None,
        description="Explicit patient identifier found in the physician request, otherwise null.",
    )

    requires_patient: bool = Field(
        default=False,
        description="True when the request requires access to an individual patient record.",
    )

    tools_to_call: list[str] = Field(
        default_factory=list,
        description="Ordered list of tools to execute. Never include export_report.",
    )

    objective: str = Field(
        description="Short description of the physician's request.",
    )

    missing_information: list[str] = Field(default_factory=list)

    requires_clarification: bool = Field(default=False)

    safety_notes: list[str] = Field(default_factory=list)


# ============================================================
# PROMPT DU PLANNER
# ============================================================

PLANNER_PROMPT = """
You are the Planner agent of MedAssist.

Your role is to understand a physician's request and create an
execution plan using only the available tools.

You select tools but DO NOT execute them.

You DO NOT:
- Diagnose patients or recommend treatments.
- Invent patient information or patient identifiers.
- Claim that unavailable data exists.
- Execute tools yourself.
- Select export_report.

AVAILABLE TOOLS:

1. patient_lookup:
   Retrieves a patient record using PatientID.

2. get_history:
   Retrieves self-reported health conditions and functional difficulties.

3. get_lab_results:
   Checks availability of laboratory results.

4. get_medications:
   Checks availability of medication prescriptions.

5. data_analysis:
   Performs descriptive calculations on patient data.

6. validate_data:
   Checks data quality and consistency.

7. export_report:
   Exports a report to PDF only after explicit physician approval.
   NEVER select this tool during planning.

PLANNING RULES:

- Use only exact tool names from the available list.
- Set requires_patient=true when the request concerns an individual patient.
- Extract patient_id only when it is explicitly present in the request.
- If no patient identifier is explicitly present, set patient_id=null.
- Never guess or invent an identifier.
- If a patient-specific request has no explicit identifier,
  set requires_clarification=true and explain that PatientID is required.
- patient_lookup must be the first tool whenever patient data is required.
- For a general patient health summary, select:
  patient_lookup, get_history, data_analysis, validate_data.
- Select get_lab_results only when laboratory information is requested
  or relevant to the task.
- Select get_medications only when medication information is requested
  or relevant to the task.
- Do not select export_report.
- Preserve the distinction between missing data and negative answers.
- Mention dataset limitations when relevant.
- For a general question that does not require an individual patient record,
  use an empty tools_to_call list and requires_patient=false.

Return only one valid JSON object with exactly these fields:
{
  "patient_id": "string or null",
  "requires_patient": true,
  "tools_to_call": ["tool_name"],
  "objective": "string",
  "missing_information": [],
  "requires_clarification": false,
  "safety_notes": []
}
"""


# ============================================================
# EXTRACTION JSON
# ============================================================

def extract_json(response_text: str) -> dict:
    """Extrait le premier objet JSON complet d'une réponse du LLM."""
    if not isinstance(response_text, str) or not response_text.strip():
        raise ValueError("The Planner returned an empty response.")

    text = response_text.strip()
    text = re.sub(
        r"^\s*```(?:json)?\s*|\s*```\s*$",
        "",
        text,
        flags=re.IGNORECASE,
    )

    decoder = json.JSONDecoder()

    # Cherche les accolades ouvrantes candidates et laisse JSONDecoder trouver
    # la fin de l'objet correspondant. Cela évite une expression gourmande {.*}.
    for index, character in enumerate(text):
        if character != "{":
            continue
        try:
            value, _end = decoder.raw_decode(text[index:])
            if isinstance(value, dict):
                return value
        except json.JSONDecodeError:
            continue

    raise ValueError("No valid JSON object found in Planner response.")


# ============================================================
# INTERPRÉTATION DE LA DEMANDE / ID PATIENT
# ============================================================

def request_requires_patient(user_request: str) -> bool:
    """Vérification déterministe prudente des demandes concernant un patient."""
    lowered = user_request.casefold()
    return any(re.search(pattern, lowered, flags=re.IGNORECASE)
               for pattern in PATIENT_REQUEST_PATTERNS)


def extract_explicit_patient_id(user_request: str) -> Optional[str]:
    """Renvoie un identifiant explicitement lié à un patient dans la demande."""
    for pattern in PATIENT_ID_PATTERNS:
        match = re.search(pattern, user_request, flags=re.IGNORECASE)
        if match:
            candidate = match.group(1).strip()
            if candidate:
                return candidate
    return None


def normalize_patient_id(raw_plan: dict) -> None:
    """Normalise les valeurs de type null ; ne jamais inventer ni déduire un identifiant."""
    patient_id = raw_plan.get("patient_id")

    if patient_id is None:
        return

    if isinstance(patient_id, (int, float)) and not isinstance(patient_id, bool):
        if isinstance(patient_id, float) and not patient_id.is_integer():
            raise ValueError("PatientID must be a whole-number or string identifier.")
        raw_plan["patient_id"] = str(int(patient_id))
        return

    if not isinstance(patient_id, str):
        raise ValueError("PatientID must be a string or null.")

    patient_id = patient_id.strip()
    if patient_id.casefold() in {"null", "none", ""}:
        raw_plan["patient_id"] = None
    else:
        raw_plan["patient_id"] = patient_id


# ============================================================
# VALIDATION DÉTERMINISTE DU PLAN
# ============================================================

def validate_plan(plan: PlannerPlan, user_request: str) -> PlannerPlan:
    """
    Applique les règles de sécurité et d'exécution indépendamment de la sortie du LLM.

    L'identifiant explicite extrait de la demande du médecin fait foi.
    Le LLM ne peut pas introduire un autre identifiant patient.
    """
    invalid_tools = [
        tool for tool in plan.tools_to_call
        if tool not in AVAILABLE_TOOLS
    ]
    if invalid_tools:
        raise ValueError(f"Planner selected unavailable tools: {invalid_tools}")

    # Supprime les doublons en conservant l'ordre d'origine.
    plan.tools_to_call = list(dict.fromkeys(plan.tools_to_call))

    # L'export ne fait jamais partie du plan exécutable du Planner.
    if "export_report" in plan.tools_to_call:
        plan.tools_to_call.remove("export_report")
        plan.safety_notes.append(
            "PDF export is excluded from planning and requires a separate "
            "explicit physician approval."
        )

    explicit_patient_id = extract_explicit_patient_id(user_request)
    request_is_patient_specific = request_requires_patient(user_request)
    patient_tools_requested = any(
        tool in PATIENT_TOOLS for tool in plan.tools_to_call
    )

    # Les outils liés au patient impliquent une tâche spécifique à un patient, même si le
    # modèle a oublié de définir requires_patient.
    requires_patient = (
        plan.requires_patient
        or request_is_patient_specific
        or patient_tools_requested
    )

    if requires_patient:
        plan.requires_patient = True

        # Ne pas faire confiance à un identifiant généré par le modèle. N'utiliser qu'un identifiant
        # explicitement extrait de la demande originale du médecin.
        plan.patient_id = explicit_patient_id

        if explicit_patient_id is None:
            plan.requires_clarification = True
            plan.tools_to_call = []
            if "Patient ID is required." not in plan.missing_information:
                plan.missing_information.append("Patient ID is required.")
            plan.safety_notes.append(
                "No patient-related tool may run until the physician "
                "provides an explicit PatientID."
            )
            return plan

        plan.requires_clarification = False
        plan.missing_information = [
            item for item in plan.missing_information
            if item != "Patient ID is required."
        ]

        # Si le LLM n'a choisi aucun outil pour une demande concernant un patient,
        # applique le plan de synthèse santé sûr par défaut.
        if not plan.tools_to_call:
            plan.tools_to_call = [
                "patient_lookup",
                "get_history",
                "data_analysis",
                "validate_data",
            ]

        # Garantit que patient_lookup est en premier dès que des outils patient sont utilisés.
        if any(tool in PATIENT_TOOLS for tool in plan.tools_to_call):
            if "patient_lookup" in plan.tools_to_call:
                plan.tools_to_call.remove("patient_lookup")
            plan.tools_to_call.insert(0, "patient_lookup")

    else:
        # Une demande qui ne concerne pas un patient ne doit pas accéder à la base patients.
        plan.patient_id = None
        plan.tools_to_call = [
            tool for tool in plan.tools_to_call
            if tool not in PATIENT_TOOLS
        ]
        plan.requires_clarification = False

    return plan


# ============================================================
# AGENT PLANNER
# ============================================================

def planner(user_request: str) -> dict:
    """
    Analyse la demande d'un médecin et génère un plan d'exécution sûr.

    Le Planner choisit les outils mais ne les exécute jamais.
    """
    if not isinstance(user_request, str) or not user_request.strip():
        return {
            "status": "invalid_input",
            "message": "A physician request is required.",
            "plan": None,
        }

    try:
        prompt = f"""
{PLANNER_PROMPT}

PHYSICIAN REQUEST:
{user_request}

Create the execution plan now.
"""

        response = llm.invoke(prompt)
        raw_plan = extract_json(response.content)

        normalize_patient_id(raw_plan)

        plan = PlannerPlan.model_validate(raw_plan)
        plan = validate_plan(plan, user_request)

        return {
            "status": "success",
            "message": (
                "Clarification required."
                if plan.requires_clarification
                else "Execution plan successfully generated."
            ),
            "plan": plan.model_dump(),
        }

    except (ValueError, ValidationError, json.JSONDecodeError) as error:
        return {
            "status": "planning_error",
            "message": str(error),
            "plan": None,
        }

    except Exception as error:
        return {
            "status": "llm_error",
            "message": str(error),
            "plan": None,
        }


# ============================================================
# TESTS MANUELS
# ============================================================

if __name__ == "__main__":
    test_requests = [
        "Prepare a health summary for patient 1 including reported conditions and available indicators.",
        "Retrieve the laboratory results and medications for patient 1.",
        "Prepare a health summary for a patient.",
        "Prepare a PDF report for patient 1.",
        "What does BMI mean?",
        "",
    ]

    for index, request in enumerate(test_requests, start=1):
        print(f"\n========== PLANNER TEST {index} ==========")
        print("\nPhysician request:")
        print(request if request else "<empty request>")

        result = planner(request)
        print("\nPlanner result:")
        print(json.dumps(result, indent=4, ensure_ascii=False, default=str))
