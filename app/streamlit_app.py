import sys
import uuid
from pathlib import Path

import streamlit as st
from langgraph.types import Command

import base64
import sys
import uuid
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components
from langgraph.types import Command

# Ajouter la racine du projet au chemin Python
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.orchestrator.graph import build_graph, create_initial_state
from src.tools.export_report import preview_report
from src.tools.patient_lookup import (
    register_patient_identity,
    search_patients_by_name,
)


# ============================================================
# CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="MedAssist",
    page_icon="🩺",
    layout="wide",
)

st.title("🩺 MedAssist")
st.caption(
    "Assistant d'aide à la synthèse des informations de santé — "
    "validation médicale obligatoire."
)


@st.cache_resource
def get_graph():
    """Compile le graphe une seule fois par processus Streamlit."""
    return build_graph()


graph = get_graph()


# ============================================================
# ÉTAT DE SESSION
# ============================================================

DEFAULTS = {
    "thread_id": None,
    "workflow_status": "idle",
    "last_error": None,
    "preview_pdf_path": None,
    "preview_thread_id": None,
    "patient_search_results": [],
    "selected_patient_id": None,
    "selected_patient_name": None,
}

for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value


def get_config():
    if not st.session_state.thread_id:
        raise RuntimeError("Aucun identifiant de workflow actif.")
    return {
        "configurable": {
            "thread_id": st.session_state.thread_id,
        }
    }


def get_snapshot():
    if not st.session_state.thread_id:
        return None
    return graph.get_state(get_config())


def get_current_state():
    snapshot = get_snapshot()
    return snapshot.values if snapshot is not None else None


def get_interrupt_payload():
    """Récupère la donnée transmise par interrupt() dans LangGraph."""
    snapshot = get_snapshot()
    if snapshot is None:
        return None

    for task in snapshot.tasks:
        for interruption in task.interrupts:
            return interruption.value

    return None


def derive_workflow_status(state):
    """Déduit le statut depuis l'état LangGraph, pas seulement la session."""
    if state is None:
        return "idle"

    if state.get("error"):
        return "error"

    if state.get("requires_clarification"):
        return "clarification"

    if get_interrupt_payload() is not None:
        return "review"

    final_status = state.get("final_status")
    if final_status in {
        "completed",
        "rejected",
        "needs_review",
        "no_patient_action",
    }:
        return final_status

    return st.session_state.workflow_status


def safe_pdf_path(file_path):
    """
    Autorise le téléchargement uniquement d'un PDF situé dans outputs/.
    Empêche d'utiliser un chemin arbitraire fourni dans l'état.
    """
    if not file_path:
        return None

    try:
        candidate = Path(file_path).resolve()
        output_dir = (PROJECT_ROOT / "outputs").resolve()
        candidate.relative_to(output_dir)

        if candidate.is_file() and candidate.suffix.lower() == ".pdf":
            return candidate
    except (OSError, ValueError, TypeError):
        return None

    return None

def display_pdf(pdf_path: Path, height: int = 800, key: str = "pdf_viewer") -> None:
    """Affiche un PDF dans Streamlit avec repli automatique si st.pdf échoue."""
    try:
        st.pdf(str(pdf_path), height=height, key=key)
        return
    except Exception:
        pass

    # Repli 1 : rendu image page par page si pypdfium2 est disponible (compatible tous navigateurs)
    try:
        import pypdfium2 as pdfium  # type: ignore

        pdf_doc = pdfium.PdfDocument(str(pdf_path))
        for page_index in range(len(pdf_doc)):
            bitmap = pdf_doc[page_index].render(scale=1.5)
            st.image(bitmap.to_pil(), use_container_width=True)
        return
    except Exception:
        pass

    # Repli 2 : lecteur HTML intégré avec message de secours si bloqué par Edge
    pdf_base64 = base64.b64encode(pdf_path.read_bytes()).decode("utf-8")
    html_viewer = f"""
        <object
            data="data:application/pdf;base64,{pdf_base64}"
            type="application/pdf"
            width="100%"
            height="{height}px"
        >
            <p style="font-family: sans-serif; color: #444;">
                L'aperçu intégré n'est pas pris en charge par ce navigateur.
                Utilisez le bouton de téléchargement ci-dessous pour ouvrir le PDF.
            </p>
        </object>
    """
    components.html(html_viewer, height=height + 20, scrolling=True)

# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:
    st.header("À propos de MedAssist")
    st.markdown(
        """
        **Architecture**
        - Planner
        - Tools
        - Writer
        - Verifier
        - Corrector
        - LangGraph
        - Ollama / Mistral

        **Sécurité**
        - Traitement local
        - Vérification des affirmations
        - Validation humaine obligatoire
        - Export contrôlé
        """
    )
    st.divider()
    st.caption("MedAssist — Prototype universitaire")


# ============================================================
# RECHERCHE ET IDENTITÉ DU PATIENT
# ============================================================

st.header("1. Rechercher un patient")

st.caption(
    "Le médecin recherche le patient par son nom ou son prénom. "
    "L'identifiant technique est conservé en arrière-plan pour accéder au dataset."
)

with st.form("patient_search_form"):
    search_query = st.text_input(
        "Nom ou prénom",
        placeholder="Exemple : Martin ou Sophie",
    )
    search_submitted = st.form_submit_button(
        "Rechercher",
        use_container_width=True,
    )

if search_submitted:
    if len(search_query.strip()) < 2:
        st.session_state.patient_search_results = []
        st.warning("Saisissez au moins deux caractères.")
    else:
        st.session_state.patient_search_results = search_patients_by_name(
            search_query.strip()
        )
        if not st.session_state.patient_search_results:
            st.info(
                "Aucun patient enregistré sous ce nom. "
                "Une identité doit d'abord être associée à un patient du dataset."
            )

search_results = st.session_state.patient_search_results
if search_results:
    result_by_id = {str(item["patient_id"]): item for item in search_results}
    options = list(result_by_id.keys())

    selected_id = st.selectbox(
        "Sélectionner le patient",
        options=options,
        format_func=lambda value: result_by_id[value]["full_name"],
        key="patient_identity_selection",
    )
    selected_identity = result_by_id[selected_id]
    st.session_state.selected_patient_id = int(selected_id)
    st.session_state.selected_patient_name = selected_identity["full_name"]
    st.success(f"Patient sélectionné : {selected_identity['full_name']}")

with st.expander("Enregistrer une identité patient (configuration initiale)"):
    st.caption(
        "Le dataset ne contenant ni nom ni prénom, une personne autorisée "
        "doit associer manuellement une identité au PatientID technique. "
        "Cette association est stockée séparément des données médicales."
    )
    with st.form("register_patient_identity_form"):
        identity_patient_id = st.text_input(
            "PatientID du dataset (réservé à la configuration)",
            placeholder="Exemple : 1",
        )
        identity_first_name = st.text_input("Prénom")
        identity_last_name = st.text_input("Nom")
        register_submitted = st.form_submit_button(
            "Enregistrer l'identité",
            use_container_width=True,
        )

    if register_submitted:
        registration = register_patient_identity(
            identity_patient_id,
            identity_first_name,
            identity_last_name,
        )
        if registration.get("status") == "success":
            st.success(
                f"Identité enregistrée : {registration['full_name']}. "
                "Vous pouvez maintenant la rechercher par son nom."
            )
        else:
            st.error(registration.get("message", "Enregistrement impossible."))


# ============================================================
# DEMANDE MÉDICALE
# ============================================================

st.header("2. Demande médicale")

with st.form("patient_request_form"):
    user_request = st.text_area(
        "Demande du médecin",
        value=(
            "Prepare a health summary including reported "
            "conditions and available indicators."
        ),
        height=120,
    )
    submitted = st.form_submit_button(
        "Lancer l'analyse",
        type="primary",
        use_container_width=True,
        disabled=not bool(st.session_state.selected_patient_id),
    )

if submitted:
    selected_patient_id = st.session_state.selected_patient_id
    selected_patient_name = st.session_state.selected_patient_name

    if not selected_patient_id:
        st.error("Veuillez d'abord rechercher et sélectionner un patient.")
    elif not user_request.strip():
        st.error("Veuillez saisir une demande.")
    else:
        complete_request = (
            f"Patient ID: {selected_patient_id}. "
            f"Patient name: {selected_patient_name}. "
            f"{user_request.strip()}"
        )

        # Chaque nouvelle demande possède son propre thread LangGraph.
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.workflow_status = "running"
        st.session_state.last_error = None
        st.session_state.preview_pdf_path = None
        st.session_state.preview_thread_id = None

        try:
            initial_state = create_initial_state(
                complete_request,
                export_requested=True,
            )
            # Ces champs permettent au graphe et au Writer de récupérer
            # l'identité d'affichage sans modifier la table médicale.
            initial_state["patient_name"] = selected_patient_name
            initial_state["patient_identity"] = {
                "patient_id": selected_patient_id,
                "full_name": selected_patient_name,
                "is_manual_display_identity": True,
            }

            with st.spinner(
                "MedAssist analyse les informations du patient..."
            ):
                graph.invoke(
                    initial_state,
                    config=get_config(),
                )

            current_state = get_current_state()
            st.session_state.workflow_status = derive_workflow_status(
                current_state
            )
            st.rerun()

        except Exception as error:
            st.session_state.workflow_status = "error"
            st.session_state.last_error = str(error)
            st.rerun()


# ============================================================
# AFFICHAGE DU WORKFLOW
# ============================================================

if st.session_state.thread_id:
    try:
        current_state = get_current_state()
        actual_status = derive_workflow_status(current_state)
        st.session_state.workflow_status = actual_status
    except Exception as error:
        current_state = None
        actual_status = "error"
        st.session_state.last_error = str(error)

    st.divider()
    st.header("2. Résultat de l'analyse")

    if actual_status == "error":
        st.error(
            st.session_state.last_error
            or (current_state or {}).get(
                "error",
                "Une erreur est survenue pendant le workflow.",
            )
        )

    elif current_state is None:
        st.warning("Aucun état de workflow disponible.")

    elif actual_status == "clarification":
        st.warning(
            "Des informations supplémentaires sont nécessaires."
        )
        plan = current_state.get("plan") or {}
        for item in plan.get("missing_information", []):
            st.write(f"- {item}")

    elif actual_status == "no_patient_action":
        st.info(
            "Cette demande ne nécessite pas de consultation d'un dossier patient. "
            "Aucun rapport patient n'a été généré."
        )

    else:
        report = current_state.get("report")
        verification = current_state.get("verification") or {}

        if report:
            st.subheader("Compte rendu médical")

            revision_meta = report.get("revision_metadata") or {}
            revision_warning = revision_meta.get("revision_warning")
            if revision_warning:
                st.warning(revision_warning)

            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric(
                    "Patient",
                    str(report.get("patient_name") or current_state.get("patient_name") or "Non renseigné"),
                )
            with col2:
                st.metric(
                    "Vérification",
                    str(
                        current_state.get(
                            "verification_status",
                            verification.get("status", "unknown"),
                        )
                    ).upper(),
                )
            with col3:
                st.metric(
                    "Statut",
                    str(current_state.get("final_status", actual_status)).upper(),
                )

            st.markdown(
                f"### {report.get('title', 'Medical summary')}"
            )
            display_name = report.get("patient_name") or current_state.get("patient_name")
            if display_name:
                st.caption(f"Patient : {display_name}")

            for section in report.get("sections", []):
                section_status = section.get("status", "unknown")
                with st.expander(
                    f"{section.get('title', 'Section')} — {section_status}",
                    expanded=True,
                ):
                    if section_status == "not_available":
                        st.info(section.get("content", "Not available"))
                    else:
                        st.write(section.get("content", ""))

            limitations = report.get("limitations", [])
            if limitations:
                st.subheader("Limites des données")
                for limitation in limitations:
                    st.warning(limitation)

            disclaimer = report.get("disclaimer")
            if disclaimer:
                st.info(disclaimer)

            with st.expander("Détails de la vérification"):
                verified_claims = verification.get("verified_claims", [])
                findings = verification.get("findings", [])

                st.write("Affirmations vérifiées :", len(verified_claims))
                st.write("Anomalies :", len(findings))

                for finding in findings:
                    st.write(finding)

        # ====================================================
        # VALIDATION DU MÉDECIN
        # ====================================================

        if actual_status == "review":
            st.divider()
            st.header("3. Validation du médecin")
            revision_count = int(current_state.get("physician_revision_count", 0))
            st.caption(f"Demandes de modification : {revision_count}/3")

            st.warning(
                "Le compte rendu doit être examiné par un médecin "
                "avant tout export."
            )

            interrupt_payload = get_interrupt_payload()
            if interrupt_payload:
                st.caption(interrupt_payload.get("message", ""))

            verification_status = current_state.get(
                "verification_status",
                verification.get("status"),
            )

            # Génère un brouillon PDF destiné uniquement à la relecture pendant que LangGraph est en pause
            # à l'étape de validation médicale. Cela n'approuve ni ne finalise le rapport.
            if verification_status == "valid" and report:
                st.subheader("Aperçu du PDF avant approbation")
                st.caption(
                    "Le document ci-dessous est un brouillon de relecture. "
                    "Il ne constitue pas une approbation médicale."
                )

                active_thread_id = st.session_state.thread_id
                if st.session_state.preview_thread_id != active_thread_id:
                    st.session_state.preview_pdf_path = None
                    st.session_state.preview_thread_id = active_thread_id

                if st.button(
                    "Générer / actualiser l'aperçu PDF",
                    key="generate_pdf_preview",
                    use_container_width=True,
                ):
                    with st.spinner("Génération du PDF provisoire..."):
                        preview_result = preview_report(report)

                    if (
                        preview_result.get("status") == "success"
                        and preview_result.get("file_path")
                    ):
                        st.session_state.preview_pdf_path = preview_result["file_path"]
                        st.success("Brouillon PDF généré.")
                    else:
                        st.session_state.preview_pdf_path = None
                        st.error(
                            preview_result.get(
                                "message",
                                "Impossible de générer l'aperçu PDF.",
                            )
                        )

                preview_path = safe_pdf_path(
                    st.session_state.preview_pdf_path
                )

                if preview_path:
                    display_pdf(
                        preview_path,
                        height=800,
                        key="medassist_pdf_preview",
                    )

                    pdf_bytes = preview_path.read_bytes()
                    st.download_button(
                        label="Télécharger le brouillon PDF",
                        data=pdf_bytes,
                        file_name=preview_path.name,
                        mime="application/pdf",
                        key="download_preview_pdf",
                    )
                elif st.session_state.preview_pdf_path:
                    st.warning(
                        "Le brouillon PDF n'est plus accessible. "
                        "Générez un nouvel aperçu."
                    )

            if verification_status != "valid":
                st.error("Le rapport n'est pas validé par le Verifier. Décisions désactivées.")
            else:
                revision_count = int(current_state.get("physician_revision_count", 0))
                st.caption(f"Demandes de modification : {revision_count}/3")
                comment = st.text_area(
                    "Commentaire du médecin",
                    key=f"physician_comment_{st.session_state.thread_id}",
                    placeholder="Ex. : raccourcir la synthèse, clarifier la présentation...",
                    height=100,
                )
                c1, c2, c3 = st.columns(3)
                with c1:
                    approve = st.button(
                        "Approuver et exporter",
                        type="primary",
                        use_container_width=True,
                    )
                with c2:
                    request_revision = st.button(
                        "Demander une modification", use_container_width=True,
                        disabled=(revision_count >= 3 or not bool(comment.strip())),
                    )
                with c3:
                    reject = st.button("Refuser définitivement", use_container_width=True)

                if approve or request_revision or reject:
                    try:
                        decision = {
                            "approved": bool(approve),
                            "request_revision": bool(request_revision),
                            "feedback": comment.strip() or (
                                "Refus définitif du compte rendu." if reject else ""
                            ),
                        }
                        with st.spinner("Traitement de la décision médicale..."):
                            graph.invoke(Command(resume=decision), config=get_config())
                        st.session_state.preview_pdf_path = None
                        st.session_state.workflow_status = (
                            "completed" if approve else
                            "revision_requested" if request_revision else "rejected"
                        )
                        st.rerun()
                    except Exception as error:
                        st.error(f"Erreur pendant la validation : {error}")



# ============================================================
# PDF FINAL APRÈS APPROBATION
# ============================================================

if st.session_state.thread_id:
    final_state = get_current_state()
    if final_state and final_state.get("final_status") == "completed":
        export_result = final_state.get("export_result") or {}
        final_pdf_path = safe_pdf_path(
            export_result.get("file_path")
            if isinstance(export_result, dict) else None
        )
        st.divider()
        st.header("4. Rapport PDF final")
        if final_pdf_path:
            st.success("Le rapport a été approuvé et exporté.")
            display_pdf(final_pdf_path, height=800, key="medassist_final_pdf")
        else:
            st.error(
                "Le workflow indique que l'export est terminé, mais le chemin du "
                "PDF final est absent ou inaccessible dans outputs/."
            )
