
from sentence_transformers import SentenceTransformer
import chromadb

from src.config import CHROMA_DIR, EMBEDDING_MODEL

COLLECTION_NAME = "medassist_style_profiles"

# Chargement unique des ressources
_model = None
_collection = None


def get_retriever_resources():
    global _model, _collection

    if _model is None:
        _model = SentenceTransformer(EMBEDDING_MODEL)

    if _collection is None:
        client = chromadb.PersistentClient(
            path=str(CHROMA_DIR)
        )
        _collection = client.get_collection(
            name=COLLECTION_NAME
        )

    if _collection.count() == 0:
        raise ValueError("The style collection is empty.")

    return _model, _collection


def retrieve_style_profiles(query: str, k: int = 3):
    if not isinstance(query, str) or not query.strip():
        raise ValueError("A non-empty query is required.")

    if k < 1:
        raise ValueError("k must be at least 1.")

    model, collection = get_retriever_resources()

    query_embedding = model.encode(
        query,
        normalize_embeddings=True
    )

    results = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=min(k, collection.count()),
        include=["documents", "metadatas", "distances"]
    )

    profiles = []

    for index in range(len(results["ids"][0])):
        profiles.append({
            "profile_id": results["ids"][0][index],
            "description": results["documents"][0][index],
            "metadata": results["metadatas"][0][index],
            "distance": results["distances"][0][index]
        })

    return profiles
