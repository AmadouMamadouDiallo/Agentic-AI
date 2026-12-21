
from langchain_ollama import ChatOllama

from src.config import OLLAMA_MODEL, OLLAMA_BASE_URL


# ==========================================
# CONFIGURATION DU LLM OLLAMA
# ==========================================

llm = ChatOllama(
    model=OLLAMA_MODEL,
    base_url=OLLAMA_BASE_URL,
    temperature=0.2,
    num_predict=2048
)


# ==========================================
# TEST DE CONNEXION AU LLM
# ==========================================

def test_llm():
    """
    Teste la connexion avec le modèle Ollama local.
    """

    try:
        response = llm.invoke(
            "Explain briefly what a medical AI assistant is."
        )

        print("\n========== OLLAMA RESPONSE ==========\n")
        print(response.content)
        print("\n=====================================\n")

        return True

    except Exception as error:
        print(f"LLM connection error: {error}")
        return False


if __name__ == "__main__":
    test_llm()
