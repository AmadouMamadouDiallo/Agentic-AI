
from pathlib import Path

# ==========================================
# CHEMINS DU PROJET
# ==========================================

# Racine du projet
BASE_DIR = Path(__file__).resolve().parent.parent

# Data
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
MEDICAL_REPORTS_DIR = DATA_DIR / "medical_reports"
CHROMA_DIR = DATA_DIR / "chroma"

# Database
DATABASE_PATH = DATA_DIR / "patients.db"

# Outputs
OUTPUTS_DIR = BASE_DIR / "outputs"

# ==========================================
# CONFIGURATION OLLAMA
# ==========================================

OLLAMA_MODEL = "mistral"
OLLAMA_BASE_URL = "http://localhost:11434"

# ==========================================
# CONFIGURATION DE L'AGENT
# ==========================================

MAX_RETRIES = 3

AGENT_NAMES = [
    "planner",
    "writer",
    "verifier",
    "corrector"
]

# ==========================================
# CONFIGURATION RAG
# ==========================================

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
RETRIEVER_K = 4
