
import json
import hashlib

from pathlib import Path
from collections import defaultdict

import chromadb
from sentence_transformers import SentenceTransformer

from src.config import (
    BASE_DIR,
    CHROMA_DIR,
    EMBEDDING_MODEL
)


# ============================================================
# CONFIGURATION
# ============================================================

PROFILES_FILE = (
    BASE_DIR
    / "data"
    / "reference_dataset"
    / "style_profiles.jsonl"
)

COLLECTION_NAME = "medassist_style_profiles"


# ============================================================
# CHARGEMENT DES PROFILS DE STYLE
# ============================================================

def load_style_profiles():

    if not PROFILES_FILE.exists():
        raise FileNotFoundError(
            f"Style profiles not found: {PROFILES_FILE}"
        )

    profiles = []

    with PROFILES_FILE.open(
        "r",
        encoding="utf-8"
    ) as file:

        for line_number, line in enumerate(file, start=1):

            if not line.strip():
                continue

            try:
                profile = json.loads(line)

                categories = profile["categories"]
                guidelines = profile["guidelines"]

                if not isinstance(categories, dict):
                    continue

                if not isinstance(guidelines, list):
                    continue

                profiles.append({
                    "categories": categories,
                    "guidelines": guidelines
                })

            except (json.JSONDecodeError, KeyError) as error:

                print(
                    f"[Embeddings] Invalid line "
                    f"{line_number}: {error}"
                )

    return profiles


# ============================================================
# DÉDOUBLONNAGE DES PROFILS
# ============================================================

def deduplicate_profiles(profiles):

    unique_profiles = {}

    for profile in profiles:

        categories = profile["categories"]

        canonical = json.dumps(
            categories,
            sort_keys=True,
            ensure_ascii=False
        )

        profile_id = hashlib.sha256(
            canonical.encode("utf-8")
        ).hexdigest()[:20]

        if profile_id not in unique_profiles:

            unique_profiles[profile_id] = {
                "categories": categories,
                "guidelines": profile["guidelines"],
                "sample_count": 1
            }

        else:
            unique_profiles[profile_id]["sample_count"] += 1

    result = []

    for profile_id, profile in unique_profiles.items():

        result.append({
            "id": profile_id,
            **profile
        })

    print(
        f"[Embeddings] Original profiles: {len(profiles)}"
    )

    print(
        f"[Embeddings] Unique profiles: {len(result)}"
    )

    return result


# ============================================================
# CRÉATION DU TEXTE À VECTORISER
# ============================================================

def build_embedding_text(profile):

    categories = profile["categories"]
    guidelines = profile["guidelines"]

    category_text = " ".join(
        f"{key}: {value.replace('_', ' ')}."
        for key, value in categories.items()
    )

    guideline_text = " ".join(guidelines)

    return (
        "Clinical report writing style. "
        + category_text
        + " "
        + guideline_text
    )


# ============================================================
# CONSTRUCTION DE LA COLLECTION CHROMA
# ============================================================

def build_vector_database():

    print("\n========== MEDASSIST EMBEDDINGS ==========")

    profiles = load_style_profiles()

    if not profiles:
        raise ValueError("No valid style profiles found.")

    unique_profiles = deduplicate_profiles(profiles)

    print("\n[Embeddings] Loading embedding model...")

    model = SentenceTransformer(EMBEDDING_MODEL)

    documents = []
    ids = []
    metadatas = []

    for profile in unique_profiles:

        document_text = build_embedding_text(profile)

        documents.append(document_text)
        ids.append(profile["id"])

        metadata = {
            "document_type": "writing_reference",
            "sample_count": profile["sample_count"]
        }

        for key, value in profile["categories"].items():
            metadata[key] = str(value)

        metadatas.append(metadata)

    print("\n[Embeddings] Generating vectors...")

    vectors = model.encode(
        documents,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    CHROMA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    client = chromadb.PersistentClient(
        path=str(CHROMA_DIR)
    )

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={
            "description": (
                "Generic medical report writing style references. "
                "No patient clinical facts."
            ),
            "hnsw:space": "cosine"
        }
    )

    print("\n[Embeddings] Updating ChromaDB...")

    collection.upsert(
        ids=ids,
        embeddings=vectors.tolist(),
        documents=documents,
        metadatas=metadatas
    )

    print("\n========== INDEX COMPLETED ==========")

    print("Profils uniques indexés :", len(ids))
    print("Collection:", COLLECTION_NAME)
    print("Vecteurs stockés :", collection.count())
    print("Chemin de la base :", CHROMA_DIR)

    return collection


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    build_vector_database()
