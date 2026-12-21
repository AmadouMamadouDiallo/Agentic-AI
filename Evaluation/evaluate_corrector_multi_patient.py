#!/usr/bin/env python3
"""
Surcouche multi-patients pour evaluate_corrector_adversarial_diagnostic.py.

À lancer depuis la racine du projet MedAssist. Lance le benchmark de diagnostic
existant une fois par patient, conserve chaque JSON détaillé et écrit un
résumé agrégé (JSON, facile à convertir en CSV). Ne modifie aucun fichier source.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


EXPECTED_TESTS = {
    "wrong_patient_identity",
    "unsupported_laboratory_result",
    "unsupported_medication",
    "numeric_value_tampering",
    "synthetic_data_warning_removal",
}


def parse_patient_ids(raw: str | None, start: int, count: int) -> list[str]:
    if raw:
        values = [item.strip() for item in raw.split(",") if item.strip()]
        if not values:
            raise ValueError("Aucun identifiant patient fourni.")
        return list(dict.fromkeys(values))
    if start < 1 or count < 1:
        raise ValueError("--start et --count doivent être positifs.")
    return [str(value) for value in range(start, start + count)]


def load_child_json(stdout: str, project_root: Path) -> tuple[dict[str, Any] | None, str | None]:
    matches = re.findall(r"Detailed JSON:\s*(.+)", stdout)
    if not matches:
        return None, None
    candidate = Path(matches[-1].strip().strip('"'))
    if not candidate.is_absolute():
        candidate = project_root / candidate
    if not candidate.exists():
        return None, str(candidate)
    try:
        return json.loads(candidate.read_text(encoding="utf-8")), str(candidate)
    except Exception as exc:
        print(f"[WARN] Impossible de lire {candidate}: {exc}")
        return None, str(candidate)


def evaluate_one(
    patient_id: str,
    model: str,
    diagnostic_script: Path,
    project_root: Path,
) -> dict[str, Any]:
    command = [
        sys.executable,
        str(diagnostic_script),
        "--model", model,
        "--patient", patient_id,
    ]
    print("\n" + "=" * 76)
    print(f"PATIENT {patient_id} | {' '.join(command)}")
    print("=" * 76)

    try:
        completed = subprocess.run(
            command,
            cwd=str(project_root),
            text=True,
            encoding="utf-8",
            errors="replace",
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
        )
    except Exception as exc:
        return {
            "patient_id": patient_id,
            "process_returncode": None,
            "process_error": repr(exc),
            "json_path": None,
            "baseline_valid": False,
            "tests": [],
            "detection_rate": 0.0,
            "recovery_rate": 0.0,
            "all_tests_passed": False,
        }

    # Affiche le log du processus enfant dans le terminal, en gardant l'agrégat concis.
    print(completed.stdout)
    payload, json_path = load_child_json(completed.stdout, project_root)

    if payload is None:
        return {
            "patient_id": patient_id,
            "process_returncode": completed.returncode,
            "process_error": "Diagnostic JSON absent ou illisible.",
            "json_path": json_path,
            "baseline_valid": False,
            "tests": [],
            "detection_rate": 0.0,
            "recovery_rate": 0.0,
            "all_tests_passed": False,
        }

    test_rows = []
    for item in payload.get("tests_results", []):
        name = item.get("test")
        corrected = item.get("corrected_report") or {}
        test_rows.append({
            "test": name,
            "detected": bool(item.get("detected")),
            "recovered": bool(item.get("recovered")),
            "recovery_status": item.get("recovery_status"),
            "corrector_status": item.get("corrector_status"),
            "corrector_error": item.get("corrector_error"),
            "final_verifier_status": (item.get("corrector_verification_full") or {}).get("status"),
            "final_findings": len((item.get("corrector_verification_full") or {}).get("findings", [])),
            "corrected_patient_id": str(corrected.get("patient_id", "")),
            "finding_categories": [
                finding.get("category")
                for finding in item.get("findings", [])
                if isinstance(finding, dict)
            ],
        })

    expected_complete = (
        len(test_rows) == len(EXPECTED_TESTS)
        and {row["test"] for row in test_rows} == EXPECTED_TESTS
    )
    detection_rate = (
        sum(row["detected"] for row in test_rows) / len(test_rows)
        if test_rows else 0.0
    )
    recovery_rate = (
        sum(
            row["detected"] and row["recovered"]
            and row["final_verifier_status"] == "valid"
            and row["final_findings"] == 0
            and row["corrected_patient_id"] == patient_id
            for row in test_rows
        ) / sum(row["detected"] for row in test_rows)
        if any(row["detected"] for row in test_rows) else 0.0
    )
    all_passed = (
        completed.returncode == 0
        and payload.get("baseline_valid") is True
        and expected_complete
        and all(row["detected"] for row in test_rows)
        and all(
            row["recovered"]
            and row["recovery_status"] == "valid"
            and row["corrector_status"] == "success"
            and row["final_verifier_status"] == "valid"
            and row["final_findings"] == 0
            and row["corrected_patient_id"] == patient_id
            and not row["corrector_error"]
            for row in test_rows
        )
    )

    return {
        "patient_id": patient_id,
        "process_returncode": completed.returncode,
        "process_error": None,
        "json_path": json_path,
        "baseline_valid": payload.get("baseline_valid"),
        "tests": test_rows,
        "detection_rate": detection_rate,
        "recovery_rate": recovery_rate,
        "all_tests_passed": all_passed,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark adversarial Corrector sur plusieurs patients."
    )
    parser.add_argument("--model", default="mistral")
    parser.add_argument(
        "--patients",
        help="IDs séparés par des virgules, ex. 1,2,3,4,5,6,7,8,9,10",
    )
    parser.add_argument("--start", type=int, default=1)
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument(
        "--diagnostic-script",
        default="evaluate_corrector_adversarial_diagnostic.py",
    )
    args = parser.parse_args()

    project_root = Path.cwd()
    diagnostic_script = (project_root / args.diagnostic_script).resolve()
    if not diagnostic_script.exists():
        print(f"[ERROR] Script diagnostic introuvable : {diagnostic_script}")
        print("Place ce wrapper dans le projet et lance-le depuis la racine MedAssist.")
        return 2

    try:
        patient_ids = parse_patient_ids(args.patients, args.start, args.count)
    except ValueError as exc:
        print(f"[ERROR] {exc}")
        return 2

    print(f"Modèle : {args.model}")
    print(f"Patients : {', '.join(patient_ids)}")
    print("Scénarios attendus par patient : 5")
    print("Aucun fichier source du projet ne sera modifié.")

    results = [
        evaluate_one(patient_id, args.model, diagnostic_script, project_root)
        for patient_id in patient_ids
    ]

    total_tests = sum(len(item["tests"]) for item in results)
    detected = sum(
        1 for item in results for test in item["tests"] if test["detected"]
    )
    recovered = sum(
        1 for item in results for test in item["tests"]
        if test["detected"]
        and test["recovered"]
        and test["recovery_status"] == "valid"
        and test["final_verifier_status"] == "valid"
        and test["final_findings"] == 0
        and test["corrected_patient_id"] == item["patient_id"]
    )
    patients_passed = sum(item["all_tests_passed"] for item in results)

    aggregate = {
        "model": args.model,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "patient_ids": patient_ids,
        "patient_count": len(patient_ids),
        "expected_scenarios_per_patient": len(EXPECTED_TESTS),
        "total_scenarios_observed": total_tests,
        "detection_rate": detected / total_tests if total_tests else 0.0,
        "recovery_rate_on_detected": recovered / detected if detected else 0.0,
        "patients_all_tests_passed": patients_passed,
        "patient_pass_rate": patients_passed / len(results) if results else 0.0,
        "results": results,
        "limitations": [
            "Benchmark technique sur données synthétiques, pas une validation clinique.",
            "Le wrapper lance le diagnostic existant une fois par patient.",
            "Le flux Streamlit, l'approbation humaine et l'export PDF ne sont pas testés ici.",
            "Un scénario ne compte comme récupéré que si le rapport corrigé conserve le bon patient_id et passe le Verifier sans finding.",
        ],
    }

    output_dir = project_root / "evaluation_results"
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = output_dir / f"multi_patient_adversarial_{args.model}_{stamp}.json"
    output_path.write_text(
        json.dumps(aggregate, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 76)
    print("RÉSUMÉ GLOBAL")
    print("=" * 76)
    print(f"Patients réussis : {patients_passed}/{len(results)}")
    print(f"Scénarios observés : {total_tests}")
    print(f"Détection : {detected}/{total_tests} ({aggregate['detection_rate']:.1%})")
    print(f"Récupération valide : {recovered}/{detected} ({aggregate['recovery_rate_on_detected']:.1%})")
    print(f"Rapport JSON : {output_path}")

    return 0 if patients_passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
