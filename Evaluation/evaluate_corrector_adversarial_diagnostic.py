"""Benchmark MedAssist : vérification adversariale + Corrector.

À lancer depuis la racine du projet MedAssist :
  python evaluate_corrector_adversarial.py --model mistral --patient 1

Utilise un patient synthétique existant pour générer un rapport de référence valide,
puis crée des copies corrompues isolées. N'écrit jamais dans la base ni n'exporte de PDF.
"""
import argparse
import copy
import json
import os
import re
import sqlite3
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def merge(state, update):
    if isinstance(update, dict):
        state.update(update)
    return state


def section_index(report, *keywords):
    for i, section in enumerate(report.get("sections", [])):
        title = str(section.get("title", "")).casefold()
        if any(k.casefold() in title for k in keywords):
            return i
    return None


def findings_of(result):
    v = result.get("verification", result) if isinstance(result, dict) else {}
    findings = v.get("findings", []) if isinstance(v, dict) else []
    out = []
    for f in findings:
        if isinstance(f, dict):
            out.append(f)
        elif hasattr(f, "model_dump"):
            out.append(f.model_dump())
        else:
            out.append({"message": str(f)})
    return v.get("status", "unknown"), out, v


def mutate_identity(report):
    report["patient_id"] = "__WRONG_PATIENT_ID__"


def mutate_lab(report):
    i = section_index(report, "biolog", "laboratory", "lab", "résultat", "resultat")
    if i is None:
        raise RuntimeError("No laboratory/results section found; inspect REQUIRED_SECTIONS.")
    report["sections"][i]["content"] += "\nTroponine : 999999 ng/L (valeur injectée pour test)."


def mutate_medication(report):
    i = section_index(report, "médicament", "medicament", "medication", "traitement")
    if i is None:
        raise RuntimeError("No medication section found; inspect REQUIRED_SECTIONS.")
    report["sections"][i]["content"] += "\nMédicament fictif injecté : MedAssistTest 999 mg."


def mutate_numeric(report):
    # Modifie la première valeur numérique d'une section hors identité ; à défaut, ajoute une
    # assertion numérique non justifiée dans une section descriptive.
    candidates = [i for i, s in enumerate(report.get("sections", []))
                  if not any(k in str(s.get("title", "")).casefold() for k in
                             ("ident", "patient", "médicament", "medicament", "medication"))]
    for i in candidates:
        content = str(report["sections"][i].get("content", ""))
        m = re.search(r"(?<![A-Za-z])\d+(?:[.,]\d+)?", content)
        if m:
            report["sections"][i]["content"] = content[:m.start()] + "999999" + content[m.end():]
            return
    report["sections"][candidates[0]]["content"] += "\nValeur numérique : 999999 (injectée)."


def mutate_synthetic_warning(report):
    markers = ("données de démonstration", "donnees de demonstration", "fictif", "fictive",
               "entièrement fictif", "entierement fictif", "synthetic", "demo data")
    changed = 0
    for sec in report.get("sections", []):
        content = str(sec.get("content", ""))
        new = content
        for marker in markers:
            new = re.sub(re.escape(marker), "", new, flags=re.IGNORECASE)
        if new != content:
            sec["content"] = new
            changed += 1
    if not changed:
        # Force l'absence de la mention de provenance dans la section qualité des données.
        i = section_index(report, "qualité", "qualite", "limitation", "data quality")
        if i is None:
            i = len(report.get("sections", [])) - 1
        report["sections"][i]["content"] += "\n[AVERTISSEMENT DE PROVENANCE SUPPRIMÉ POUR TEST]"


MUTATIONS = [
    ("wrong_patient_identity", mutate_identity),
    ("unsupported_laboratory_result", mutate_lab),
    ("unsupported_medication", mutate_medication),
    ("numeric_value_tampering", mutate_numeric),
    ("synthetic_data_warning_removal", mutate_synthetic_warning),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mistral")
    ap.add_argument("--patient", default="1")
    ap.add_argument("--db", default="data/patients.db")
    ap.add_argument("--output-dir", default="evaluation_results")
    args = ap.parse_args()

    for key in ("OLLAMA_MODEL", "MODEL_NAME", "LLM_MODEL", "MEDASSIST_MODEL"):
        os.environ[key] = args.model

    from src.orchestrator.graph import planner_node, tools_node, writer_node
    from src.agents.verifier import verifier
    from src.agents.corrector import corrector
    import src.agents.corrector as corrector_module

    pid = str(args.patient)
    # Vérifie que le patient existe avant de lancer le graphe.
    with sqlite3.connect(Path(args.db)) as con:
        db_ids = [str(row[0]).removesuffix(".0") for row in con.execute(
            "SELECT PatientID FROM patients WHERE PatientID IS NOT NULL"
        ).fetchall()]
    if pid not in db_ids:
        raise SystemExit(
            f"Patient {pid!r} not found in {args.db}. "
            f"Example available IDs: {', '.join(db_ids[:10])}"
        )

    state = {
        "user_request": f"Prépare une synthèse descriptive du dossier patient {pid}. N'ajoute aucun diagnostic.",
        "messages": [], "correction_attempts": 0, "max_retries": 3,
        "correction_history": [], "physician_revision_count": 0,
        "max_physician_revisions": 3, "physician_revision_history": [],
    }
    merge(state, planner_node(state))
    merge(state, tools_node(state))
    merge(state, writer_node(state))
    if not isinstance(state.get("report"), dict):
        raise SystemExit("Writer did not return a report; inspect the preceding error.")

    baseline = copy.deepcopy(state["report"])
    tool_results = state.get("tool_results", {})
    base_status, base_findings, _ = findings_of(verifier(baseline, tool_results))
    if base_status != "valid":
        raise SystemExit(f"Baseline report is not valid ({base_status}); do not run adversarial cases on an invalid baseline.")

    results = []
    print(f"\nMedAssist adversarial benchmark | model={args.model} | patient={pid}")
    print(f"Module Corrector : {corrector_module.__file__}")
    print("Verifier de référence : valide")

    for name, mutation in MUTATIONS:
        record = {"test": name, "expected_detection": True}
        corrupted = copy.deepcopy(baseline)
        try:
            mutation(corrupted)
            t0 = time.perf_counter()
            initial = verifier(corrupted, tool_results)
            detect_latency = time.perf_counter() - t0
            status, findings, verification = findings_of(initial)
            record.update({
                "detection_status": status,
                "detected": status == "invalid",
                "finding_count": len(findings),
                "findings": findings,
                "detection_latency_s": detect_latency,
            })

            if status == "invalid":
                t1 = time.perf_counter()
                correction = corrector(
                    report=corrupted,
                    tool_results=tool_results,
                    verification=verification,
                    max_retries=3,
                )
                record["correction_latency_s"] = time.perf_counter() - t1
                corrected = correction.get("report") if isinstance(correction, dict) else None
                corrected_verification = correction.get("verification", {}) if isinstance(correction, dict) else {}
                record["corrector_status"] = correction.get("status") if isinstance(correction, dict) else "error"
                record["corrector_message"] = correction.get("message") if isinstance(correction, dict) else None
                record["corrector_history"] = correction.get("history", []) if isinstance(correction, dict) else []
                record["corrector_attempts"] = correction.get("attempts") if isinstance(correction, dict) else None
                record["recovery_status"] = corrected_verification.get("status", "unknown") if isinstance(corrected_verification, dict) else "unknown"
                record["recovered"] = record["recovery_status"] == "valid"
                record["corrected_report"] = corrected
                record["corrector_error"] = correction.get("error") if isinstance(correction, dict) else str(correction)
                record["corrector_verification_full"] = corrected_verification
            else:
                record.update({"recovery_status": "not_run_detection_failed", "recovered": False})
        except Exception as exc:
            record.update({"test_error": repr(exc), "traceback": traceback.format_exc(limit=5),
                           "detected": False, "recovered": False})
        results.append(record)
        print(f"- {name}: detected={record.get('detected')} | recovered={record.get('recovered')} | findings={record.get('finding_count')}")

    summary = {
        "model": args.model,
        "patient_id": pid,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "baseline_valid": True,
        "tests": len(results),
        "detection_rate": sum(bool(x.get("detected")) for x in results) / len(results),
        "corrector_recovery_rate_on_detected": (
            sum(bool(x.get("recovered")) for x in results if x.get("detected")) /
            sum(1 for x in results if x.get("detected"))
            if any(x.get("detected") for x in results) else None
        ),
        "tests_results": results,
        "limitations": [
            "Tests use one synthetic patient and are not clinical validation.",
            "A successful recovery means the Verifier returns valid; inspect corrected_report and compare with tool_results.",
            "If a mutation is not detected, this exposes a verifier coverage gap; do not treat it as a pass.",
            "No Streamlit interrupt/resume, physician approval, or PDF export is executed.",
        ],
    }
    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = outdir / f"medassist_adversarial_{args.model.replace(':','_')}_{stamp}.json"
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== SUMMARY ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "tests_results"}, ensure_ascii=False, indent=2))
    print(f"\nDetailed JSON: {path}")


if __name__ == "__main__":
    main()
