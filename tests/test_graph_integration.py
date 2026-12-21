"""
MedAssist — tests d'intégration LangGraph.

À lancer depuis la racine du projet :
    python tests/test_graph_integration.py

Scénarios couverts :
1. Rapport valide -> approbation explicite -> export PDF.
2. Première vérification invalide simulée -> Corrector -> nouvelle vérification
   valide -> approbation explicite -> export PDF.
3. Rapport valide -> refus du médecin -> aucun export PDF.

Ces tests utilisent les vrais agents, outils, données locales et le vrai export PDF,
sauf le premier résultat du Verifier dans le scénario 2, volontairement simulé.
"""

from __future__ import annotations

import importlib
import sys
import uuid
from pathlib import Path
from typing import Any

# Permet l'import du package src lorsque le script est lancé depuis la racine.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from langgraph.types import Command
except ImportError as exc:
    raise SystemExit(
        "LangGraph est introuvable. Active l'environnement virtuel puis "
        "installe les dépendances du projet."
    ) from exc

graph_module = importlib.import_module("src.orchestrator.graph")


def make_config(label: str) -> dict[str, Any]:
    """Crée un thread_id unique pour isoler chaque scénario."""
    return {
        "configurable": {
            "thread_id": f"medassist-integration-{label}-{uuid.uuid4().hex[:10]}"
        }
    }


def invoke_until_physician_review(
    app: Any,
    label: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Exécute le graphe jusqu'à son interruption pour validation humaine."""
    config = make_config(label)

    initial_state = graph_module.create_initial_state(
        (
            "Prepare a health summary for patient 1 including "
            "reported conditions and available descriptive indicators."
        ),
        export_requested=True,
    )

    result = app.invoke(initial_state, config=config)

    # Selon la version de LangGraph, l'interruption peut être présente dans
    # le résultat ou uniquement dans le snapshot du checkpointer.
    snapshot = app.get_state(config)
    interrupted = bool(result.get("__interrupt__"))

    if not interrupted:
        interrupted = any(
            task.interrupts
            for task in snapshot.tasks
        )

    if not interrupted:
        raise AssertionError(
            f"{label}: le workflow n'a pas attendu la validation du médecin. "
            f"final_status={result.get('final_status')!r}, "
            f"error={result.get('error')!r}, "
            f"verification_status={result.get('verification_status')!r}"
        )

    state = snapshot.values
    assert state.get("export_requested") is True, (
        f"{label}: export_requested devrait être True."
    )
    assert state.get("physician_approved") is not True, (
        f"{label}: le rapport ne doit pas être approuvé avant la décision humaine."
    )

    print(f"[PASS] {label}: workflow suspendu avant décision du médecin.")
    return config, result


def resume_physician_decision(
    app: Any,
    config: dict[str, Any],
    *,
    approved: bool,
    feedback: str | None = None,
) -> dict[str, Any]:
    """Reprend le graphe avec une décision humaine explicite."""
    decision = {
        "approved": approved,
        "feedback": feedback or (
            "Integration test: approved."
            if approved
            else "Integration test: rejected."
        ),
    }
    return app.invoke(Command(resume=decision), config=config)


def assert_report_is_valid(result: dict[str, Any], label: str) -> None:
    """Vérifie les invariants structurels essentiels du rapport."""
    verification = result.get("verification", {})
    assert isinstance(verification, dict), (
        f"{label}: objet verification absent ou invalide."
    )
    assert verification.get("status") == "valid", (
        f"{label}: rapport attendu valide, reçu: {verification!r}"
    )
    assert not verification.get("findings"), (
        f"{label}: le Verifier signale encore des anomalies: "
        f"{verification.get('findings')!r}"
    )

    report = result.get("report", {})
    assert isinstance(report, dict) and report, (
        f"{label}: rapport absent ou invalide."
    )

    sections = report.get("sections", [])
    assert isinstance(sections, list) and len(sections) == 8, (
        f"{label}: 8 sections attendues, reçu {len(sections) if isinstance(sections, list) else type(sections).__name__}."
    )

    # Le nombre de claims dépend des données disponibles pour le patient.
    # On vérifie donc qu'ils existent, sans imposer un nombre fixe obsolète.
    claims = report.get("claims", [])
    assert isinstance(claims, list) and len(claims) > 0, (
        f"{label}: la liste des affirmations doit être non vide."
    )

    presentation = report.get("presentation", {})
    assert isinstance(presentation, dict), (
        f"{label}: métadonnées de présentation absentes ou invalides."
    )
    assert presentation.get("chronology") == "no_clear_timeline", (
        f"{label}: paramètre de chronologie inattendu: {presentation!r}"
    )

    print(
        f"[PASS] {label}: rapport valide, "
        f"{len(sections)} sections, {len(claims)} affirmations, "
        f"0 anomalie."
    )


def assert_pdf_export_succeeded(result: dict[str, Any], label: str) -> None:
    """Vérifie le statut de l'export et l'existence du PDF."""
    assert result.get("physician_approved") is True, (
        f"{label}: approbation explicite absente."
    )
    assert result.get("final_status") == "completed", (
        f"{label}: final_status attendu 'completed', "
        f"reçu {result.get('final_status')!r}. "
        f"Erreur={result.get('error')!r}"
    )
    assert result.get("export_status") == "success", (
        f"{label}: export_status attendu 'success', "
        f"reçu {result.get('export_status')!r}. "
        f"Résultat={result.get('export_result')!r}"
    )

    export_result = result.get("export_result")
    assert isinstance(export_result, dict), (
        f"{label}: résultat d'export absent ou invalide: {export_result!r}"
    )
    assert export_result.get("status") == "success", (
        f"{label}: export PDF non confirmé: {export_result!r}"
    )

    file_path = export_result.get("file_path")
    if file_path:
        pdf_path = Path(file_path)
        assert pdf_path.is_file(), (
            f"{label}: le chemin PDF retourné n'existe pas: {pdf_path}"
        )
        assert pdf_path.suffix.lower() == ".pdf", (
            f"{label}: le fichier généré n'est pas un PDF: {pdf_path}"
        )
        print(f"[PASS] PDF créé : {pdf_path}")
    else:
        print(
            "[INFO] L'outil confirme l'export, mais ne retourne pas de "
            "file_path exploitable pour contrôler le fichier sur disque."
        )


def test_valid_report_approved_and_exported() -> None:
    print("\n========== TEST 1 : RAPPORT VALIDE + APPROBATION + PDF ==========")
    app = graph_module.build_graph()

    config, _ = invoke_until_physician_review(app, "approved")
    paused_state = app.get_state(config).values
    assert paused_state.get("verification_status") == "valid", (
        "Test 1: le rapport devrait être valide avant la validation humaine."
    )

    result = resume_physician_decision(app, config, approved=True)

    assert_report_is_valid(result, "Test 1")
    assert_pdf_export_succeeded(result, "Test 1")
    print("[PASS] Test 1 terminé : approbation et export PDF confirmés.")


def test_invalid_report_corrected_then_approved() -> None:
    print("\n========== TEST 2 : RAPPORT INVALIDE + CORRECTOR + PDF ==========")

    original_verifier = graph_module.verifier
    calls = {"count": 0}

    def simulate_first_verification_failure(
        report: dict[str, Any],
        tool_results: dict[str, Any],
    ) -> dict[str, Any]:
        calls["count"] += 1
        if calls["count"] == 1:
            print("[TEST] Simulation d'un premier échec du Verifier.")
            return {
                "status": "invalid",
                "findings": [
                    "Integration test: invalidité initiale volontairement simulée."
                ],
            }
        return original_verifier(report, tool_results)

    graph_module.verifier = simulate_first_verification_failure

    try:
        app = graph_module.build_graph()
        config, _ = invoke_until_physician_review(app, "corrected")
    finally:
        # Toujours restaurer le Verifier réel, même si le scénario échoue.
        graph_module.verifier = original_verifier

    paused_state = app.get_state(config).values

    assert calls["count"] >= 1, (
        "Test 2: le Verifier n'a pas été appelé."
    )
    assert paused_state.get("corrector_status") == "success", (
        "Test 2: le Corrector n'a pas réussi. "
        f"corrector_status={paused_state.get('corrector_status')!r}, "
        f"error={paused_state.get('error')!r}"
    )
    assert paused_state.get("correction_attempts", 0) >= 1, (
        "Test 2: aucune tentative de correction enregistrée."
    )
    assert paused_state.get("verification_status") == "valid", (
        "Test 2: le rapport corrigé n'a pas été revalidé."
    )

    result = resume_physician_decision(app, config, approved=True)

    assert_report_is_valid(result, "Test 2")
    assert result.get("corrector_status") == "success"
    assert_pdf_export_succeeded(result, "Test 2")
    print(
        "[PASS] Test 2 terminé : rapport corrigé, revérifié, "
        "approuvé et exporté."
    )


def test_physician_rejects_report_no_export() -> None:
    print("\n========== TEST 3 : REFUS DU MÉDECIN — AUCUN PDF ==========")
    app = graph_module.build_graph()

    config, _ = invoke_until_physician_review(app, "rejected")
    paused_state = app.get_state(config).values

    assert paused_state.get("verification_status") == "valid", (
        "Test 3: le rapport doit être valide avant le refus du médecin."
    )

    result = resume_physician_decision(app, config, approved=False)

    assert result.get("physician_approved") is False, (
        "Test 3: le refus du médecin n'a pas été enregistré."
    )
    assert result.get("final_status") == "rejected", (
        f"Test 3: final_status inattendu: {result.get('final_status')!r}"
    )
    assert result.get("export_status") == "rejected", (
        f"Test 3: export_status inattendu: {result.get('export_status')!r}"
    )
    assert result.get("export_result") is None, (
        "Test 3: un résultat d'export ne devrait pas exister après un refus."
    )

    print("[PASS] Test 3 terminé : refus enregistré, export PDF bloqué.")


def main() -> None:
    print("=" * 68)
    print("MEDASSIST — TESTS D'INTÉGRATION LANGGRAPH")
    print("=" * 68)

    tests = [
        test_valid_report_approved_and_exported,
        test_invalid_report_corrected_then_approved,
        test_physician_rejects_report_no_export,
    ]

    failures: list[tuple[str, str]] = []

    for test in tests:
        try:
            test()
        except Exception as exc:
            failures.append((test.__name__, repr(exc)))
            print(f"\n[FAIL] {test.__name__}: {exc}")

    print("\n" + "=" * 68)
    print("RÉSUMÉ DES TESTS")
    print("=" * 68)
    print(f"Réussis : {len(tests) - len(failures)}/{len(tests)}")
    print(f"Échoués : {len(failures)}/{len(tests)}")

    if failures:
        for name, error in failures:
            print(f"- {name}: {error}")
        raise SystemExit(1)

    print("\n========== ALL MEDASSIST INTEGRATION TESTS PASSED ==========")


if __name__ == "__main__":
    main()
