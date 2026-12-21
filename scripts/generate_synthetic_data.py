import argparse
import json
from src.synthetic.scenario_manager import generate_for_all_patients, generate_for_patient

def main():
    parser = argparse.ArgumentParser(
        description="Génère des scénarios biologiques et médicamenteux synthétiques MedAssist."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--patient-id", type=int, help="Générer le scénario d'un seul PatientID.")
    group.add_argument("--all", action="store_true", help="Générer un scénario pour chaque patient.")
    args = parser.parse_args()

    result = (
        generate_for_patient(args.patient_id)
        if args.patient_id is not None
        else generate_for_all_patients()
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if result.get("status") != "success":
        raise SystemExit(1)

if __name__ == "__main__":
    main()
