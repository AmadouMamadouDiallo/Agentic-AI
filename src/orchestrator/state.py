from typing import Any, TypedDict


class MedAssistState(TypedDict, total=False):
    """État partagé échangé par le workflow LangGraph de MedAssist."""

    # Demande initiale et identité du patient
    user_request: str
    patient_id: str | int | None
    patient_name: str | None
    patient_identity: dict[str, Any] | None

    # Planner
    plan: dict[str, Any]
    planner_status: str
    planner_message: str
    requires_clarification: bool

    # Exécution des outils
    tool_results: dict[str, Any]
    executed_tools: list[str]
    tool_errors: list[str]
    patient_data: dict[str, Any] | None
    history: dict[str, Any] | None
    lab_results: dict[str, Any] | None
    medications: dict[str, Any] | None
    analysis: dict[str, Any] | None
    data_validation: dict[str, Any] | None

    # Writer
    report: dict[str, Any]
    claims: list[dict[str, Any]]
    writer_status: str

    # Verifier
    verification: dict[str, Any]
    verification_status: str
    correction_feedback: list[str]
    verifier_status: str

    # Corrector
    correction_attempts: int
    max_retries: int
    correction_history: list[dict[str, Any]]
    corrector_status: str

    # Validation médicale et historique des décisions
    physician_approved: bool | None
    physician_feedback: str | None
    physician_decision_timestamp: str | None
    physician_decision_history: list[dict[str, Any]]

    # Boucle de révision médicale
    physician_revision_requested: bool
    physician_revision_count: int
    max_physician_revisions: int
    physician_revision_history: list[dict[str, Any]]

    # Export
    export_requested: bool
    export_result: dict[str, Any] | None
    export_status: str

    # Gestion du workflow
    messages: list[str]
    error: str | None
    final_status: str
