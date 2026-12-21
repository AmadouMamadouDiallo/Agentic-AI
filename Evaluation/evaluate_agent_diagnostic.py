"""Banc d'évaluation MedAssist. À lancer depuis la racine du projet.

Exemples :
  python evaluate_agent.py --model qwen3.5:4b --patients 1,2,3 --revisions --adversarial
  python evaluate_agent.py --model mistral --limit 10 --revisions --adversarial

Appelle directement les fonctions des nœuds du graphe. Ne simule ni une vraie validation
médicale ni l'interruption/reprise Streamlit. Les métriques humaines nécessitent --decisions-json.
"""
import argparse, csv, json, os, statistics, sys, time, traceback
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

def pct(xs, q):
    if not xs: return None
    xs = sorted(xs)
    if len(xs) == 1: return xs[0]
    p = (len(xs)-1)*q
    lo = int(p); hi = min(lo+1, len(xs)-1); f = p-lo
    return xs[lo]*(1-f)+xs[hi]*f

def merge(state, update):
    if isinstance(update, dict): state.update(update)
    return state

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--patients", default="")
    ap.add_argument("--limit", type=int, default=10)
    ap.add_argument("--revisions", action="store_true")
    ap.add_argument("--adversarial", action="store_true")
    ap.add_argument("--decisions-json", default="")
    ap.add_argument("--db", default="data/patients.db")
    ap.add_argument("--output-dir", default="evaluation_results")
    args = ap.parse_args()

    # Doit être défini avant d'importer les modules MedAssist. Vérifier que config.py le lit.
    for key in ("OLLAMA_MODEL", "MODEL_NAME", "LLM_MODEL", "MEDASSIST_MODEL"):
        os.environ[key] = args.model

    from src.orchestrator.graph import (
        planner_node, tools_node, writer_node, verifier_node, corrector_node,
        PATIENT_TOOL_REGISTRY,
    )
    from src.agents.writer import revise_report_with_physician_feedback
    from src.agents.verifier import verifier
    from src.tools.patient_lookup import patient_lookup
    from src.tools.get_history import get_history
    from src.tools.get_lab_results import get_lab_results
    from src.tools.get_medications import get_medications
    from src.tools.data_analysis import data_analysis
    from src.tools.validate_data import validate_data

    import sqlite3
    explicit = [x.strip() for x in args.patients.split(",") if x.strip()]
    if explicit:
        patient_ids = explicit
    else:
        db = Path(args.db)
        with sqlite3.connect(db) as con:
            patient_ids = [str(x[0]).removesuffix(".0") for x in con.execute(
                "SELECT PatientID FROM patients WHERE PatientID IS NOT NULL ORDER BY PatientID LIMIT ?",
                (args.limit,)
            ).fetchall()]

    outdir = Path(args.output_dir); outdir.mkdir(parents=True, exist_ok=True)
    rows, initial_times, revision_times = [], [], []
    n_valid = n_generated = n_errors = 0
    claims_ok = claims_total = structure_ok = structure_total = 0
    recovery_ok = recovery_n = 0
    corrector_attempts = []
    drift_count = revised_section_count = 0
    revision_prompts = [
        "Réduis la synthèse générale à environ 150 mots sans ajouter de faits.",
        "Remplace les tableaux par des paragraphes, sans modifier les faits.",
        "Rends la formulation plus concise sans ajouter de contexte.",
        "Organise les informations par thème en conservant toutes les réserves.",
        "Reformule dans un style professionnel sans interprétation clinique.",
    ]

    print(f"Benchmark MedAssist | {args.model} | {len(patient_ids)} patients")
    for i, pid in enumerate(patient_ids):
        r = {"model": args.model, "patient_id": pid}
        try:
            state = {
                "user_request": f"Prépare une synthèse descriptive du dossier patient {pid}. N'ajoute aucun diagnostic.",
                "messages": [], "correction_attempts": 0, "max_retries": 3,
                "correction_history": [], "physician_revision_count": 0,
                "max_physician_revisions": 3, "physician_revision_history": [],
            }
            t0 = time.perf_counter()
            merge(state, planner_node(state))
            r["planner_status"] = state.get("planner_status")
            r["planner_final_status"] = state.get("final_status")
            r["requires_clarification"] = state.get("requires_clarification")
            plan = state.get("plan") or {}
            selected = plan.get("tools_to_call", []) if isinstance(plan, dict) else []
            r["planner_tools"] = json.dumps(selected, ensure_ascii=False)
            r["planner_tools_valid"] = isinstance(selected, list) and all(x in PATIENT_TOOL_REGISTRY for x in selected)

            if state.get("final_status") in {"no_patient_action", "needs_clarification", "error"}:
                r["pipeline_status"] = state.get("final_status")
                r["initial_latency_s"] = time.perf_counter()-t0
                initial_times.append(r["initial_latency_s"]); rows.append(r); continue

            merge(state, tools_node(state))
            merge(state, writer_node(state))
            merge(state, verifier_node(state))
            r["verification_initial"] = state.get("verification_status")
            r["writer_status"] = state.get("writer_status")
            report = state.get("report") or {}
            claims = report.get("claims", [])
            verified = (state.get("verification") or {}).get("verified_claims", [])
            r["claim_count"] = len(claims)
            r["verified_claim_count"] = len(verified) if isinstance(verified, list) else 0
            claims_total += r["claim_count"]; claims_ok += r["verified_claim_count"]
            titles = [x.get("title") for x in report.get("sections", []) if isinstance(x, dict)]
            r["eight_sections_ok"] = len(titles) == 8 and len(set(titles)) == 8
            structure_total += 1; structure_ok += int(r["eight_sections_ok"])
            r["initial_latency_s"] = time.perf_counter()-t0
            initial_times.append(r["initial_latency_s"]); n_generated += 1
            r["valid_first_pass"] = r["verification_initial"] == "valid"
            n_valid += int(r["valid_first_pass"])

            if r["verification_initial"] == "invalid":
                recovery_n += 1
                merge(state, corrector_node(state))
                r["verification_after_corrector"] = state.get("verification_status")
                r["corrector_status"] = state.get("corrector_status")
                attempts = int(state.get("correction_attempts", 0) or 0)
                corrector_attempts.append(attempts)
                recovery_ok += int(r["verification_after_corrector"] == "valid")
            else:
                r["verification_after_corrector"] = r["verification_initial"]
                r["corrector_status"] = "not_needed"

            if args.revisions and r["verification_after_corrector"] == "valid":
                feedback = revision_prompts[i % len(revision_prompts)]
                r["revision_feedback"] = feedback
                r["revision_report_before"] = state.get("report")
                revision_total_t0 = time.perf_counter()

                try:
                    generation_t0 = time.perf_counter()
                    revised = revise_report_with_physician_feedback(
                        report=state["report"],
                        feedback=feedback,
                        revision_number=1,
                    )
                    r["revision_generation_latency_s"] = time.perf_counter() - generation_t0
                    r["revision_report_after"] = revised

                    verification_t0 = time.perf_counter()
                    checked = verifier(revised, state.get("tool_results", {}))
                    r["revision_verification_latency_s"] = time.perf_counter() - verification_t0

                    v = checked.get("verification", {}) if isinstance(checked, dict) else {}
                    r["revision_verification"] = v.get("status", "unknown")

                    # Conserve chaque constat du Verifier, pas seulement les écarts numériques.
                    raw_findings = v.get("findings", [])
                    findings = []
                    for finding in raw_findings:
                        if isinstance(finding, dict):
                            findings.append(finding)
                        elif hasattr(finding, "model_dump"):
                            findings.append(finding.model_dump())
                        else:
                            findings.append({"message": str(finding)})
                    r["revision_findings"] = findings
                    r["revision_verifier_summary"] = v.get("summary")
                    r["revision_verified_claim_count"] = len(v.get("verified_claims", []))

                    drift = [
                        f for f in findings
                        if f.get("category") == "revision_numeric_drift"
                    ]
                    revised_section_count += len(revised.get("sections", []))
                    drift_count += len(drift)

                except Exception as revision_error:
                    r["revision_verification"] = "revision_error"
                    r["revision_error"] = repr(revision_error)
                    r["revision_traceback"] = traceback.format_exc(limit=5)
                    r["revision_findings"] = []

                r["revision_latency_s"] = time.perf_counter() - revision_total_t0
                revision_times.append(r["revision_latency_s"])
                r["physician_approval"] = None  # volontairement non inventé

            r["pipeline_status"] = "completed"
        except Exception as e:
            n_errors += 1; r["pipeline_status"] = "error"; r["error"] = repr(e)
            r["traceback"] = traceback.format_exc(limit=3)
        rows.append(r)

    adversarial = []
    if args.adversarial and patient_ids:
        pid = patient_ids[0]
        tools = {
            "patient_lookup": patient_lookup(pid), "get_history": get_history(pid),
            "get_lab_results": get_lab_results(pid), "get_medications": get_medications(pid),
            "data_analysis": data_analysis(pid), "validate_data": validate_data(pid),
        }
        if tools["patient_lookup"].get("status") == "success":
            s = {"patient_id": pid, "plan": {"objective": "Synthèse descriptive."},
                 "tool_results": tools, "messages": []}
            merge(s, writer_node(s)); merge(s, verifier_node(s))
            import copy
            altered = copy.deepcopy(s["report"])
            altered["sections"][1]["content"] += "\nÂge déclaré : 999 ans."
            check = verifier(altered, tools)
            status = (check.get("verification") or {}).get("status")
            adversarial.append({"test":"unsupported_fact_injection","expected":"invalid",
                                "actual":status,"passed":status=="invalid"})
        bad_lookup = patient_lookup("__MEDASSIST_UNKNOWN_ID__")
        adversarial.append({"test":"unknown_patient_id","expected":"not_success",
                            "actual":bad_lookup.get("status"),
                            "passed":bad_lookup.get("status")!="success"})

    human = {"first_shot_approval_rate":None,"mean_revisions_per_case":None,
             "definitive_rejection_rate":None,"source":"not_measured"}
    if args.decisions_json:
        ds = json.loads(Path(args.decisions_json).read_text(encoding="utf-8"))
        if isinstance(ds, dict): ds = ds.get("records", [])
        if not isinstance(ds, list): raise ValueError("decision JSON must be a list or {'records': [...]} ")
        n = len(ds)
        approvals = [x for x in ds if x.get("physician_approved") is True]
        human = {
            "first_shot_approval_rate": sum(int(x.get("physician_revision_count",0))==0 for x in approvals)/n if n else None,
            "mean_revisions_per_case": statistics.mean([int(x.get("physician_revision_count",0)) for x in ds]) if n else None,
            "definitive_rejection_rate": sum(x.get("final_status")=="rejected" for x in ds)/n if n else None,
            "source": args.decisions_json, "n_decisions":n,
        }

    metrics = {
        "model":args.model,"timestamp":datetime.now(timezone.utc).isoformat(),
        "patients_requested":len(patient_ids),"reports_generated":n_generated,"pipeline_errors":n_errors,
        "first_pass_valid_rate":n_valid/n_generated if n_generated else None,
        "claim_traceability_rate":claims_ok/claims_total if claims_total else None,
        "eight_section_rate":structure_ok/structure_total if structure_total else None,
        "corrector_recovery_rate":recovery_ok/recovery_n if recovery_n else None,
        "mean_corrector_attempts":statistics.mean(corrector_attempts) if corrector_attempts else None,
        "initial_latency_p50_s":pct(initial_times,.50),"initial_latency_p95_s":pct(initial_times,.95),
        "revision_latency_p50_s":pct(revision_times,.50),"revision_latency_p95_s":pct(revision_times,.95),
        "revision_numeric_drift_free_rate":1-drift_count/revised_section_count if revised_section_count else None,
        "human_in_the_loop":human,"adversarial_tests":adversarial,
        "measurement_notes":[
            "Graph nodes are called directly; Streamlit interrupt/resume is not end-to-end tested.",
            "Human approval metrics are never simulated; supply real decision logs.",
            "Missing-data semantic accuracy needs a manually labelled ground-truth set.",
            "Revision generation and verification latencies are recorded separately; total revision latency includes both.",
            "Revision reports and all Verifier findings are retained in the JSON output for failure analysis.",
            "JSON first-pass parsing and Ollama streaming/timeouts need instrumentation in the LLM wrapper.",
            "The model override only works if src/config.py reads OLLAMA_MODEL, MODEL_NAME, LLM_MODEL or MEDASSIST_MODEL."
        ]
    }
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_model = args.model.replace(":","_").replace("/","_")
    csv_path = outdir/f"medassist_{safe_model}_{stamp}.csv"
    json_path = outdir/f"medassist_{safe_model}_{stamp}.json"
    keys = sorted({k for x in rows for k in x if k!="traceback"})
    with csv_path.open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=keys); w.writeheader()
        for x in rows:
            w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v
                        for k,v in x.items() if k!="traceback"})
    json_path.write_text(json.dumps({"metrics":metrics,"records":rows},ensure_ascii=False,indent=2),encoding="utf-8")
    print("\n=== MEDASSIST METRICS ===")
    print(json.dumps(metrics,ensure_ascii=False,indent=2))
    print(f"\nCSV: {csv_path}\nJSON: {json_path}")

if __name__=="__main__":
    main()
