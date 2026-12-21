
from pathlib import Path
from datetime import datetime
import re

from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    HRFlowable,
    KeepTogether,
    PageBreak
)

from src.config import OUTPUTS_DIR


# ============================================================
# CONFIGURATION PDF
# ============================================================

PAGE_SIZE = A4

TITLE_COLOR = colors.HexColor("#183B56")
SECTION_COLOR = colors.HexColor("#286A8C")


# ============================================================
# GESTION DES FICHIERS
# ============================================================

def safe_filename(patient_id):
    """Crée un nom de fichier PDF unique et sûr."""

    safe_id = re.sub(
        r"[^a-zA-Z0-9_-]",
        "_",
        str(patient_id)
    )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    return f"compte_rendu_{safe_id}_{timestamp}.pdf"


# ============================================================
# MISE EN FORME DU TEXTE
# ============================================================

def format_value(value):
    """Convert Python values into readable text."""

    if value is None:
        return "Non disponible"

    if isinstance(value, dict):

        if not value:
            return "Aucune information disponible"

        return "; ".join(
            f"{key}: {format_value(val)}"
            for key, val in value.items()
        )

    if isinstance(value, list):

        if not value:
            return "Aucune information disponible"

        return ", ".join(
            format_value(item)
            for item in value
        )

    return str(value)


def markdown_to_reportlab(text):
    """Convertit uniquement les passages Markdown **gras** en balisage ReportLab sûr."""
    value = format_value(text)
    parts = re.split(r"(\*\*.*?\*\*)", value, flags=re.DOTALL)
    rendered = []
    for part in parts:
        if part.startswith("**") and part.endswith("**") and len(part) >= 4:
            rendered.append(f"<b>{escape(part[2:-2])}</b>")
        else:
            rendered.append(escape(part))
    return "".join(rendered).replace("\n", "<br/>")


def make_paragraph(text, style):
    """Crée un paragraphe ReportLab sûr en conservant le gras Markdown."""
    return Paragraph(markdown_to_reportlab(text), style)


def add_text_paragraphs(elements, content, styles):
    """Affiche le texte en paragraphes séparés, en conservant les lignes vides voulues."""
    text = format_value(content)
    blocks = [block.strip() for block in re.split(r"\n\s*\n", text) if block.strip()]
    if not blocks:
        elements.append(Paragraph("Aucune information disponible.", styles["ReportBody"]))
        return
    for block in blocks:
        elements.append(make_paragraph(block, styles["ReportBody"]))



# ============================================================
# STYLES PDF
# ============================================================

def normalize_presentation(presentation=None):
    """
    N'accepte qu'une petite liste autorisée d'options de présentation.
    Ces réglages n'affectent que la mise en page du PDF, jamais le contenu clinique.
    """
    presentation = presentation if isinstance(presentation, dict) else {}

    detail_level = presentation.get("detail_level", "detailed")
    organization = presentation.get("organization", "section_based")
    structure = presentation.get("structure", "mixed")
    chronology = presentation.get("chronology", "no_clear_timeline")
    use_tables = presentation.get("use_tables", True)
    hidden_sections = presentation.get("hidden_sections", [])
    show_audit_appendix = presentation.get("show_audit_appendix", True)
    if not isinstance(show_audit_appendix, bool):
        show_audit_appendix = True
    if not isinstance(use_tables, bool):
        use_tables = True
    if not isinstance(hidden_sections, list):
        hidden_sections = []

    if detail_level not in {"concise", "moderate", "detailed"}:
        detail_level = "detailed"

    if organization not in {"section_based", "paragraph_based"}:
        organization = "section_based"

    if structure not in {"mixed", "presentation_then_course"}:
        structure = "mixed"

    if chronology not in {"explicit_timeline", "no_clear_timeline"}:
        chronology = "no_clear_timeline"

    return {
        "detail_level": detail_level,
        "organization": organization,
        "structure": structure,
        "chronology": chronology,
        "use_tables": use_tables,
        "show_audit_appendix": show_audit_appendix,
        "hidden_sections": hidden_sections,
    }


def create_styles(presentation=None):

    presentation = normalize_presentation(presentation)

    styles = getSampleStyleSheet()

    styles.add(
        ParagraphStyle(
            name="ReportTitle",
            parent=styles["Title"],
            fontSize=19,
            leading=24,
            alignment=TA_CENTER,
            textColor=TITLE_COLOR,
            spaceAfter=12
        )
    )

    styles.add(
        ParagraphStyle(
            name="SectionTitle",
            parent=styles["Heading2"],
            fontSize=12,
            leading=16,
            textColor=SECTION_COLOR,
            spaceBefore=12,
            spaceAfter=7
        )
    )

    # Les réglages issus du RAG n'influencent que la présentation visuelle.
    detail_level = presentation["detail_level"]
    organization = presentation["organization"]

    if detail_level == "concise":
        body_font_size, body_leading, body_space = 8.8, 12, 3
    elif detail_level == "moderate":
        body_font_size, body_leading, body_space = 9, 13, 5
    else:
        body_font_size, body_leading, body_space = 9.2, 14, 6

    if organization == "paragraph_based":
        body_space += 2

    styles.add(
        ParagraphStyle(
            name="ReportBody",
            parent=styles["BodyText"],
            fontSize=body_font_size,
            leading=body_leading,
            spaceAfter=body_space
        )
    )

    styles.add(
        ParagraphStyle(
            name="SmallNote",
            parent=styles["BodyText"],
            fontSize=8,
            leading=11,
            textColor=colors.HexColor("#555555")
        )
    )

    styles.add(
        ParagraphStyle(
            name="TableHeader",
            parent=styles["BodyText"],
            fontSize=9,
            leading=12,
            textColor=colors.white
        )
    )

    return styles


# ============================================================
# CONSTRUCTION DES SECTIONS PDF
# ============================================================

def format_status_label(status):
    labels = {
        "available": "DISPONIBLE",
        "partially_available": "PARTIELLEMENT DISPONIBLE",
        "not_available": "NON DISPONIBLE",
        "synthetic_demo_only": "DONNÉES FICTIVES — DÉMONSTRATION UNIQUEMENT",
    }
    return labels.get(str(status), str(status).replace("_", " ").upper())


def add_synthetic_demo_warning(story, styles, section_title=None):
    """Rend les données de démo synthétiques visiblement non cliniques dans chaque export PDF."""
    warning_style = ParagraphStyle(
        name="SyntheticDemoWarning",
        parent=styles["SmallNote"],
        fontSize=9,
        leading=13,
        textColor=colors.HexColor("#7C2D12"),
        borderColor=colors.HexColor("#FDBA74"),
        borderWidth=1,
        borderPadding=7,
        backColor=colors.HexColor("#FFF7ED"),
        spaceBefore=4,
        spaceAfter=8,
    )
    heading = (
        f"<b>DONNÉES FICTIVES — {escape(str(section_title))}</b><br/>"
        if section_title else "<b>DONNÉES FICTIVES — DÉMONSTRATION UNIQUEMENT</b><br/>"
    )
    story.append(Paragraph(
        heading
        + "Ces exemples ne sont pas des mesures réalisées sur le patient "
        "et ne correspondent pas à des prescriptions médicales. "
        "Ils ne doivent pas être interprétés comme des données cliniques "
        "ni utilisés pour une décision médicale.",
        warning_style,
    ))
    story.append(Spacer(1, 5))


def add_section(story, title, content, styles, status=None, use_tables=True):
    """Ajoute une section structurée au PDF, y compris des tableaux à partir des lignes libellées."""

    section_title = str(title)

    if status:
        section_title += f" ({format_status_label(status)})"

    elements = [
        Paragraph(
            escape(section_title),
            styles["SectionTitle"]
        )
    ]

    # Dictionnaire -> tableau à deux colonnes
    if isinstance(content, dict) and use_tables:

        rows = [[
            make_paragraph("Champ", styles["TableHeader"]),
            make_paragraph("Information", styles["TableHeader"])
        ]]

        for key, value in content.items():

            rows.append([
                make_paragraph(key, styles["ReportBody"]),
                make_paragraph(value, styles["ReportBody"])
            ])

        table = Table(
            rows,
            colWidths=[5 * cm, 11 * cm],
            repeatRows=1,
            hAlign="LEFT"
        )

        table.setStyle(
            TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), TITLE_COLOR),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.lightgrey),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 7),
                ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ])
        )

        elements.append(table)

    elif isinstance(content, dict):
        # Quand les tableaux sont désactivés, chaque champ de métadonnées reste un
        # paragraphe lisible au lieu d'aplatir le dictionnaire sur une seule ligne.
        if not content:
            elements.append(Paragraph("Aucune information disponible.", styles["ReportBody"]))
        else:
            for key, value in content.items():
                add_text_paragraphs(
                    elements,
                    f"**{key} :** {format_value(value)}",
                    styles,
                )

    # Convertit le texte « Libellé : valeur » en vrai tableau à deux colonnes pour
    # les sections cliniques explicitement tabulaires. La formulation source est conservée.
    elif (
        isinstance(content, str)
        and use_tables
        and str(title).strip().lower() in {
            "conditions de santé rapportées",
            "indicateurs descriptifs",
            "capacités fonctionnelles et sensorielles",
        }
    ):
        parsed_rows = []
        # Le contenu du Writer peut être un seul paragraphe avec des phrases séparées
        # par ". ". On ne coupe qu'avant un nouveau libellé en majuscule ; les décimales
        # comme 37.73 ne sont donc pas coupées.
        candidate_lines = []
        for raw_line in content.splitlines():
            candidate_lines.extend(
                re.split(r"(?<=[.!?])\s+(?=[A-ZÀ-ÖØ-Þ])", raw_line.strip())
            )
        for raw_line in candidate_lines:
            line = raw_line.strip()
            if not line:
                continue
            if ":" in line:
                label, value = line.split(":", 1)
                parsed_rows.append((label.strip(), value.strip()))
            else:
                parsed_rows.append(("Information", line))
        if parsed_rows:
            rows = [[
                make_paragraph("Élément", styles["TableHeader"]),
                make_paragraph("Résultat / information", styles["TableHeader"]),
            ]]
            for label, value in parsed_rows:
                rows.append([
                    make_paragraph(label, styles["ReportBody"]),
                    make_paragraph(value, styles["ReportBody"]),
                ])
            table = Table(rows, colWidths=[6 * cm, 10 * cm], repeatRows=1, hAlign="LEFT")
            table.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), TITLE_COLOR),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.lightgrey),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]))
            elements.append(table)
        else:
            elements.append(Paragraph("Aucune information disponible.", styles["ReportBody"]))

    # Liste -> puces
    elif isinstance(content, list):

        if not content:
            elements.append(Paragraph("Aucune information disponible.", styles["ReportBody"]))
        elif not use_tables:
            for item in content:
                add_text_paragraphs(elements, format_value(item), styles)
        else:
            for item in content:
                elements.append(
                    Paragraph(
                        f"&bull; {escape(format_value(item))}",
                        styles["ReportBody"]
                    )
                )

    # Texte ou autre valeur. Pour les sections cliniques, quand les tableaux sont désactivés,
    # chaque affirmation libellée devient son propre paragraphe. Cela rend
    # le changement de mise en page visible même si le Writer a fourni une seule longue ligne.
    else:
        clinical_titles = {
            "conditions de santé rapportées",
            "indicateurs descriptifs",
            "capacités fonctionnelles et sensorielles",
        }
        if (
            isinstance(content, str)
            and not use_tables
            and str(title).strip().lower() in clinical_titles
        ):
            candidate_lines = []
            for raw_line in content.splitlines():
                candidate_lines.extend(
                    re.split(r"(?<=[.!?])\s+(?=[A-ZÀ-ÖØ-Þ])", raw_line.strip())
                )
            for line in candidate_lines:
                if line.strip():
                    elements.append(make_paragraph(line.strip(), styles["ReportBody"]))
        else:
            add_text_paragraphs(elements, content, styles)

    story.append(KeepTogether(elements))
    story.append(Spacer(1, 8))


# ============================================================
# PRÉSENTATION DES SECTIONS CLINIQUES
# ============================================================

FUNCTIONAL_LABEL_HINTS = (
    "difficulté à marcher",
    "difficulté à s'habiller",
    "difficulté à effectuer",
    "difficulté à se concentrer",
    "difficulté auditive",
    "difficulté visuelle",
    "surdité",
    "cécité",
)


def add_health_and_functional_section(story, title, content, styles, status=None, use_tables=True):
    """Visually separate functional/sensory items without changing their wording."""
    if not isinstance(content, str):
        add_section(story, title, content, styles, status, use_tables=use_tables)
        return

    lines = [line.strip() for line in content.splitlines() if line.strip()]
    health_lines = []
    functional_lines = []
    for line in lines:
        normalized = line.lower()
        if any(hint in normalized for hint in FUNCTIONAL_LABEL_HINTS):
            functional_lines.append(line)
        else:
            health_lines.append(line)

    add_section(story, title, "\n".join(health_lines), styles, status, use_tables=use_tables)
    if functional_lines:
        add_section(
            story,
            "Capacités fonctionnelles et sensorielles",
            "\n".join(functional_lines),
            styles,
            "available",
            use_tables=use_tables,
        )


def add_audit_appendix(story, report, styles, use_tables=True):
    """Ajoute une annexe séparée et traçable pour la matrice d'audit des champs."""
    matrix = report.get("audit_matrix")
    if not isinstance(matrix, list) or not matrix:
        return

    story.append(PageBreak())
    story.append(Paragraph("ANNEXE — MATRICE D’EXHAUSTIVITÉ ET DE TRAÇABILITÉ", styles["SectionTitle"]))
    story.append(Paragraph(
        "Cette annexe documente les variables examinées, leur valeur brute, "
        "leur interprétation et leur provenance technique. Elle complète la synthèse "
        "clinique sans se substituer à la lecture des données sources.",
        styles["SmallNote"],
    ))
    story.append(Spacer(1, 8))

    summary = report.get("audit_summary")
    if not use_tables:
        if isinstance(summary, dict) and summary:
            story.append(Paragraph("Bilan de l’audit", styles["SectionTitle"]))
            labels = {
                "total_fields": "Variables examinées",
                "reported_values": "Valeurs renseignées",
                "positive_responses": "Réponses positives",
                "negative_responses": "Réponses négatives",
                "unknown_or_missing": "Inconnues ou manquantes",
                "columns_not_available": "Colonnes indisponibles",
            }
            for key, label in labels.items():
                if key in summary:
                    add_text_paragraphs(story, f"**{label} :** {summary[key]}", styles)
        story.append(Paragraph("Détail des variables", styles["SectionTitle"]))
        for item in matrix:
            if not isinstance(item, dict):
                continue
            raw = item.get("raw_value")
            raw_text = "Non renseignée" if raw is None else format_value(raw)
            source = item.get("source_path") or "; ".join(item.get("source_fields") or []) or "Non précisée"
            label = item.get("label") or item.get("field") or "Variable"
            interpretation = item.get("interpretation_label") or item.get("interpretation") or "Non interprétée"
            add_text_paragraphs(
                story,
                f"**{label} :** valeur brute : {raw_text}. Interprétation : {interpretation}. Source : {source}.",
                styles,
            )
        return

    if isinstance(summary, dict):
        summary_rows = [[
            make_paragraph("Indicateur", styles["TableHeader"]),
            make_paragraph("Nombre", styles["TableHeader"]),
        ]]
        summary_labels = {
            "total_fields": "Variables examinées",
            "reported_values": "Valeurs renseignées",
            "positive_responses": "Réponses positives",
            "negative_responses": "Réponses négatives",
            "unknown_or_missing": "Inconnues ou manquantes",
            "columns_not_available": "Colonnes indisponibles",
        }
        for key, label in summary_labels.items():
            if key in summary:
                summary_rows.append([
                    make_paragraph(label, styles["ReportBody"]),
                    make_paragraph(str(summary[key]), styles["ReportBody"]),
                ])
        summary_table = Table(summary_rows, colWidths=[10 * cm, 3 * cm], repeatRows=1, hAlign="LEFT")
        summary_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), TITLE_COLOR),
            ("GRID", (0, 0), (-1, -1), 0.35, colors.lightgrey),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 5),
            ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]))
        story.append(summary_table)
        story.append(Spacer(1, 12))

    rows = [[
        make_paragraph("Variable", styles["TableHeader"]),
        make_paragraph("Valeur brute", styles["TableHeader"]),
        make_paragraph("Interprétation", styles["TableHeader"]),
        make_paragraph("Source", styles["TableHeader"]),
    ]]
    for item in matrix:
        if not isinstance(item, dict):
            continue
        raw = item.get("raw_value")
        raw_text = "Non renseignée" if raw is None else format_value(raw)
        source = item.get("source_path") or "; ".join(item.get("source_fields") or []) or "Non précisée"
        rows.append([
            make_paragraph(item.get("label") or item.get("field") or "—", styles["SmallNote"]),
            make_paragraph(raw_text, styles["SmallNote"]),
            make_paragraph(item.get("interpretation_label") or item.get("interpretation") or "Non interprétée", styles["SmallNote"]),
            make_paragraph(source, styles["SmallNote"]),
        ])

    audit_table = Table(
        rows,
        colWidths=[3.2 * cm, 2.2 * cm, 3.2 * cm, 8.4 * cm],
        repeatRows=1,
        hAlign="LEFT",
    )
    audit_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), TITLE_COLOR),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.lightgrey),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(audit_table)


# ============================================================
# VALIDATION DU RAPPORT
# ============================================================

def validate_report(report):
    """Vérifie que le rapport contient les informations requises."""

    if not isinstance(report, dict) or not report:
        return False, "Un rapport valide au format dictionnaire est requis."

    patient_id = report.get("patient_id")

    if patient_id is None or str(patient_id).strip() == "":
        return False, "Le compte rendu doit contenir un identifiant patient."

    sections = report.get("sections")

    if not isinstance(sections, list) or not sections:
        return False, "Le rapport ne contient aucune section structurée."

    for section in sections:

        if not isinstance(section, dict):
            return False, "Chaque section du rapport doit être un dictionnaire."

        if not section.get("title"):
            return False, "Une section du rapport ne possède pas de titre."

        if "content" not in section:
            return False, "Une section du rapport ne possède pas de contenu."

        status = section.get("status")
        if status is not None and status not in {
            "available",
            "partially_available",
            "not_available",
            "synthetic_demo_only",
        }:
            return False, f"Statut de section non reconnu : {status!r}."

    return True, "La structure du compte rendu est valide."


# ============================================================
# EXPORT DU RAPPORT
# ============================================================

def export_report(report, physician_approved=False, _preview=False, physician_decision=None):
    """
    Exporte en PDF un rapport structuré produit par le Writer.

    Les réglages optionnels report["presentation"] ne contrôlent que la mise en page.
    Ils ne réécrivent, ne déduisent ni ne modifient jamais le contenu clinique.

    L'export est bloqué tant qu'une approbation médicale explicite
    n'a pas été fournie par le workflow de validation humaine.
    """

    # 1. Vérification de l'approbation humaine

    if physician_approved is not True and _preview is not True:

        return {
            "status": "approval_required",
            "message": (
                "Le compte rendu ne peut pas être exporté sans "
                "approbation explicite du médecin."
            ),
            "file_path": None
        }

    # 2. Validation de la structure du rapport

    is_valid, validation_message = validate_report(report)

    if not is_valid:

        return {
            "status": "invalid_report",
            "message": validation_message,
            "file_path": None
        }

    patient_id = report["patient_id"]
    sections = report["sections"]
    physician_decision = physician_decision if isinstance(physician_decision, dict) else {}

    # 3. Préparation du dossier de sortie

    try:

        OUTPUTS_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        filename = safe_filename(patient_id)
        output_path = OUTPUTS_DIR / filename

        # 4. Initialisation du document PDF

        document = SimpleDocTemplate(
            str(output_path),
            pagesize=PAGE_SIZE,
            rightMargin=2 * cm,
            leftMargin=2 * cm,
            topMargin=2 * cm,
            bottomMargin=2 * cm
        )

        # Les métadonnées de présentation optionnelles sont produites par le Writer à partir
        # des profils de style récupérés. Elles contrôlent la mise en page, pas les faits du rapport.
        presentation = normalize_presentation(report.get("presentation"))
        styles = create_styles(presentation)
        use_tables = presentation["use_tables"]
        hidden_sections = set(presentation["hidden_sections"])
        story = []

        # ----------------------------------------------------
        # HEADER
        # ----------------------------------------------------

        story.append(
            Paragraph(
                "MEDASSIST - COMPTE RENDU PATIENT",
                styles["ReportTitle"]
            )
        )

        story.append(
            HRFlowable(
                width="100%",
                thickness=1,
                color=SECTION_COLOR
            )
        )

        story.append(Spacer(1, 12))

        has_synthetic_demo_sections = any(
            isinstance(section, dict)
            and section.get("status") == "synthetic_demo_only"
            for section in sections
        )
        if has_synthetic_demo_sections:
            add_synthetic_demo_warning(story, styles)

        if _preview:
            draft_style = ParagraphStyle(
                name="DraftWarning",
                parent=styles["SmallNote"],
                fontSize=10,
                leading=14,
                alignment=TA_CENTER,
                textColor=colors.HexColor("#9A3412"),
                borderColor=colors.HexColor("#FDBA74"),
                borderWidth=1,
                borderPadding=7,
                backColor=colors.HexColor("#FFF7ED"),
                spaceAfter=12,
            )
            story.append(
                Paragraph(
                    "<b>BROUILLON — NON VALIDÉ</b><br/>"
                    "Document provisoire destiné à la relecture médicale. "
                    "Il ne constitue pas un compte rendu approuvé.",
                    draft_style,
                )
            )
            story.append(Spacer(1, 6))

        # ----------------------------------------------------
        # MÉTADONNÉES DU RAPPORT
        # ----------------------------------------------------

        identity = report.get("patient_identity")
        if not isinstance(identity, dict):
            identity = {}
        patient_name = (
            report.get("patient_name")
            or identity.get("full_name")
            or identity.get("display_name")
        )
        metadata = {
            "Nom affiché": patient_name if patient_name else "Non renseigné",
            "Nature de l'identité": (
                "Identité de démonstration associée manuellement"
                if patient_name
                else "Identité non renseignée"
            ),
            "Identifiant technique du patient": patient_id,
            "Date du compte rendu": datetime.now().strftime(
                "%d/%m/%Y %H:%M"
            ),
            "Statut du document": (
                "BROUILLON — NON VALIDÉ"
                if _preview
                else "Approbation du médecin confirmée"
            )
        }

        add_section(
            story,
            "INFORMATIONS DU COMPTE RENDU",
            metadata,
            styles,
            use_tables=use_tables
        )

        # ----------------------------------------------------
        # SECTIONS DU RAPPORT WRITER
        # ----------------------------------------------------

        has_limitations_section = False

        for section in sections:

            title = section.get(
                "title",
                "Section sans titre"
            )

            content = section.get(
                "content",
                "Non disponible"
            )

            status = section.get(
                "status",
                "partially_available"
            )

            normalized_title = str(title).lower()

            is_synthetic_demo = status == "synthetic_demo_only"

            # Une préférence de présentation ne doit jamais masquer une section de données
            # synthétiques critique pour la sécurité dans le document exporté.
            if str(title) in hidden_sections and not is_synthetic_demo:
                continue

            if is_synthetic_demo:
                add_synthetic_demo_warning(story, styles, section_title=title)

            if (
                "limitation" in normalized_title
                or "quality" in normalized_title
                or "qualité" in normalized_title
            ):
                has_limitations_section = True

            if str(title).strip().lower() == "conditions de santé rapportées":
                add_health_and_functional_section(
                    story, title, content, styles, status, use_tables=use_tables
                )
            else:
                add_section(
                    story,
                    title,
                    content,
                    styles,
                    status,
                    use_tables=use_tables
                )

        # ----------------------------------------------------
        # LIMITES SUPPLÉMENTAIRES
        # ----------------------------------------------------

        limitations = report.get("limitations", [])

        if limitations and not has_limitations_section:

            add_section(
                story,
                "LIMITES DES DONNÉES",
                limitations,
                styles,
                use_tables=use_tables,
            )

        # ----------------------------------------------------
        # ANNEXE D'AUDIT TECHNIQUE
        # ----------------------------------------------------

        if presentation.get("show_audit_appendix", True):
            add_audit_appendix(story, report, styles, use_tables=use_tables)

        # La décision du médecin n'est enregistrée que dans le PDF final approuvé.
        if not _preview and physician_approved is True:
            decision_rows = {
                "Décision": "APPROUVÉ PAR LE MÉDECIN",
                "Date et heure de validation": physician_decision.get("timestamp") or "Non renseignée",
                "Commentaire du médecin": physician_decision.get("feedback") or "Aucun commentaire",
            }
            add_section(
                story, "VALIDATION MÉDICALE", decision_rows, styles,
                use_tables=use_tables
            )

            history = physician_decision.get("history") or []
            if history and use_tables:
                history_rows = [[
                    make_paragraph("Décision", styles["TableHeader"]),
                    make_paragraph("Date et heure", styles["TableHeader"]),
                    make_paragraph("Commentaire", styles["TableHeader"]),
                ]]
                for item in history:
                    if isinstance(item, dict):
                        history_rows.append([
                            make_paragraph(str(item.get("decision", "—")).upper(), styles["SmallNote"]),
                            make_paragraph(str(item.get("timestamp") or "—"), styles["SmallNote"]),
                            make_paragraph(str(item.get("feedback") or "—"), styles["SmallNote"]),
                        ])
                history_table = Table(history_rows, colWidths=[3.2 * cm, 5.0 * cm, 8.8 * cm], repeatRows=1, hAlign="LEFT")
                history_table.setStyle(TableStyle([
                    ("BACKGROUND", (0, 0), (-1, 0), TITLE_COLOR),
                    ("GRID", (0, 0), (-1, -1), 0.35, colors.lightgrey),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 4),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ]))
                story.append(Spacer(1, 6))
                story.append(history_table)
            elif history:
                story.append(Paragraph("Historique des décisions médicales", styles["SectionTitle"]))
                for item in history:
                    if isinstance(item, dict):
                        line = (
                            f"Décision : {item.get('decision', '—')}\n"
                            f"Date et heure : {item.get('timestamp') or '—'}\n"
                            f"Commentaire : {item.get('feedback') or '—'}"
                        )
                        add_text_paragraphs(story, line, styles)

        # ----------------------------------------------------
        # DISCLAIMER
        # ----------------------------------------------------

        disclaimer = report.get(
            "disclaimer",
            (
                "Ce document est fondé sur les informations "
                "disponibles dans le jeu de données fourni. Il ne "
                "constitue pas un diagnostic médical ni une "
                "décision thérapeutique."
            )
        )

        story.append(Spacer(1, 15))

        story.append(
            Paragraph(
                "<b>AVERTISSEMENT IMPORTANT</b><br/>"
                + escape(str(disclaimer)).replace("\n", "<br/>"),
                styles["SmallNote"]
            )
        )

        # ----------------------------------------------------
        # GÉNÉRATION DU PDF
        # ----------------------------------------------------

        document.build(story)

        # 5. Renvoie le résultat de l'export

        return {
            "status": "success",
            "message": "Compte rendu PDF généré avec succès.",
            "patient_id": str(patient_id),
            "presentation_applied": presentation,
            "file_path": str(output_path)
        }

    except Exception as error:

        return {
            "status": "export_error",
            "message": str(error),
            "file_path": None
        }




# ============================================================
# APERÇU DU RAPPORT — BROUILLON POUR RELECTURE MÉDICALE
# ============================================================

def preview_report(report):
    """
    Génère un PDF provisoire pour relecture visuelle.

    Cette fonction n'approuve pas le rapport. Le document généré
    est visiblement marqué comme brouillon et ne doit pas être considéré comme final.
    """
    return export_report(
        report,
        physician_approved=False,
        _preview=True,
    )


# ============================================================
# TEST MANUEL
# ============================================================

if __name__ == "__main__":

    print("\n========== TEST D’EXPORT DU COMPTE RENDU ==========")

    # Exemple de rapport utilisant les données actuelles du patient 1.
    # Ceci est une donnée de test technique, pas un rapport clinique.

    sample_report = {
        "patient_id": 1,

        "sections": [

            {
                "title": "Identification du patient",
                "content": {
                    "Identifiant patient": 1,
                    "Sexe": "Femme",
                    "Catégorie d’âge": "75 à 79 ans"
                },
                "status": "available"
            },

            {
                "title": "Informations générales",
                "content": {
                    "État de santé général": "Passable"
                },
                "status": "available"
            },

            {
                "title": "Conditions de santé rapportées",
                "content": [
                    "Angine de poitrine : réponse rapportée comme présente",
                    "Asthme : réponse rapportée comme présente",
                    "Cancer de la peau : réponse rapportée comme présent",
                    "Arthrite : réponse rapportée comme présente",
                    "Diabète : réponse rapportée comme présent",
                    "Infarctus du myocarde : réponse rapportée comme absent",
                    "AVC : réponse rapportée comme absent"
                ],
                "status": "available"
            },

            {
                "title": "Indicateurs descriptifs",
                "content": {
                    "IMC enregistré": 32.10,
                    "IMC calculé": 31.92,
                    "Différence": -0.18
                },
                "status": "available"
            },

            {
                "title": "Résultats biologiques",
                "content": (
                    "Aucun résultat biologique détaillé n’est "
                    "disponible dans le jeu de données."
                ),
                "status": "not_available"
            },

            {
                "title": "Médicaments",
                "content": (
                    "Aucune donnée relative aux médicaments n’est disponible. "
                    "La prise actuelle de médicaments ne peut pas être déterminée."
                ),
                "status": "not_available"
            },

            {
                "title": "Qualité des données et limites",
                "content": [
                    "Les informations sont fondées sur les réponses du jeu de données.",
                    "Les conditions de santé ne sont pas vérifiées de manière indépendante.",
                    "Aucun résultat biologique détaillé n’est disponible.",
                    "Aucune donnée relative aux médicaments n’est disponible.",
                    "Aucun diagnostic clinique ni aucune prédiction de risque ne sont produits."
                ],
                "status": "available"
            },

            {
                "title": "Synthèse générale",
                "content": (
                    "Cette synthèse présente les informations "
                    "disponibles dans le jeu de données pour le patient sélectionné."
                ),
                "status": "available"
            }
        ],

        "disclaimer": (
            "Ce document est fondé sur les informations disponibles "
            "dans le jeu de données fourni. Il ne constitue pas "
            "un diagnostic médical ni une décision thérapeutique. "
            "Son contenu doit être examiné par un médecin qualifié."
        )
    }

    # Test 1 : export sans approbation
    print("\nTest 1 - Sans approbation du médecin")

    blocked_result = export_report(
        sample_report,
        physician_approved=False
    )

    print(blocked_result)

    # Test 2 : approbation humaine simulée
    print("\nTest 2 - Simulation de l’approbation du médecin")

    confirmation = input(
        "\nSaisir APPROUVER LE TEST pour simuler l’approbation : "
    )

    if confirmation == "APPROUVER LE TEST":

        export_result = export_report(
            sample_report,
            physician_approved=True
        )

        print("\nRésultat de l’export :")
        print(export_result)

    else:

        print("\nExport annulé.")

    print("\n========== FIN DES TESTS ==========")
