
from pathlib import Path

from pypdf import PdfReader
from langchain_core.documents import Document

from src.config import MEDICAL_REPORTS_DIR


SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}


def load_pdf(file_path: Path) -> str:
    """Extrait le texte d'un document PDF."""

    reader = PdfReader(str(file_path))

    pages = []

    for page in reader.pages:
        text = page.extract_text()

        if text:
            pages.append(text)

    return "\n".join(pages)


def load_text(file_path: Path) -> str:
    """Lit un document texte ou Markdown."""

    try:
        return file_path.read_text(encoding="utf-8")

    except UnicodeDecodeError:
        return file_path.read_text(encoding="cp1252")


def load_document(file_path: Path) -> str:
    """Load one supported document."""

    extension = file_path.suffix.lower()

    if extension == ".pdf":
        return load_pdf(file_path)

    if extension in {".txt", ".md"}:
        return load_text(file_path)

    return ""


def load_medical_reports() -> list[Document]:
    """
    Charge des rapports médicaux anonymisés comme références de rédaction.

    Ces documents ne doivent jamais être traités comme des informations
    factuelles sur le patient analysé.
    """

    documents = []

    if not MEDICAL_REPORTS_DIR.exists():
        print("[RAG Loader] Medical reports directory not found.")
        return documents

    files = sorted(
        file_path
        for file_path in MEDICAL_REPORTS_DIR.rglob("*")
        if file_path.is_file()
        and file_path.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    for file_path in files:

        try:
            content = load_document(file_path).strip()

            if not content:
                print(f"[RAG Loader] Empty document: {file_path.name}")
                continue

            document = Document(
                page_content=content,
                metadata={
                    "source": file_path.name,
                    "document_type": "writing_reference",
                    "usage": "style_and_structure_only"
                }
            )

            documents.append(document)

            print(f"[RAG Loader] Loaded: {file_path.name}")

        except Exception as error:
            print(
                f"[RAG Loader] Failed to load "
                f"{file_path.name}: {error}"
            )

    print(
        f"\n[RAG Loader] Total documents loaded: "
        f"{len(documents)}"
    )

    return documents


if __name__ == "__main__":

    print("\n========== MEDASSIST RAG LOADER TEST ==========")

    documents = load_medical_reports()

    print("\nNumber of documents:", len(documents))

    if documents:
        print("\nFirst document metadata:")
        print(documents[0].metadata)

        print("\nFirst 500 characters:")
        print(documents[0].page_content[:500])
