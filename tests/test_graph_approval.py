
from langgraph.types import Command

from src.orchestrator.graph import (
    build_graph,
    create_initial_state
)

app = build_graph()

config = {
    "configurable": {
        "thread_id": "medassist-approval-test"
    }
}

initial_state = create_initial_state(
    "Prepare a health summary for patient 1 including reported conditions and available indicators."
)

print("\nStarting MedAssist...")
result = app.invoke(initial_state, config=config)

print("\nWorkflow interrupted for physician review.")

# Simule une validation médicale explicite pour ce test
result = app.invoke(
    Command(
        resume={
            "approved": True,
            "feedback": "Report reviewed and approved."
        }
    ),
    config=config
)

print("\n========== FINAL RESULT ==========")
print("Statut final :", result.get("final_status"))
print("Approuvé par le médecin :", result.get("physician_approved"))
print("Messages:", result.get("messages"))
print("Résultat de l'export :", result.get("export_result"))
