"""
Configurazione centrale per NormaXplain
"""
import os
from pathlib import Path
from dotenv import load_dotenv

# Carica .env
load_dotenv()

# Root del progetto
ROOT = Path(__file__).resolve().parent.parent

# Directories
DOCS_DIR = ROOT / "docs"
VAR_DIR = ROOT / "var"
VAR_DIR.mkdir(exist_ok=True)

# FAISS paths
FAISS_PREFIX = str(VAR_DIR / "faiss_document_store")
SQLITE_PATH = VAR_DIR / "faiss_docstore.db"
SQLITE_URL = f"sqlite:///{SQLITE_PATH}"
PROCESSED_FILES_JSON = VAR_DIR / "processed_files.json"
BM25_INDEX_PATH = VAR_DIR / "bm25_index.json"

# Embedding config
EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
EMBEDDING_DIM = 384
TOP_K = 10

# Reranker config
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")

# LLM config (Gemma via Google Generative Language API)
API_KEY = os.getenv("API_KEY")
GEMMA_MODEL = "gemma-3-27b-it"
GEMMA_URL = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMMA_MODEL}:generateContent"

# Chunking config
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 150

# BM25 config
BM25_K1 = 1.5
BM25_B = 0.75
BM25_WEIGHT = 0.55
DENSE_WEIGHT = 0.45

# Supported file extensions
SUPPORTED_EXT = {".pdf", ".txt", ".docx", ".png", ".jpg", ".jpeg", ".md", ".rtf", ".xml", ".akn"}

# Ontology paths
TRANSPARENCY_JSONLD_CANDIDATES = [
    ROOT / "ontologies" / "Transparency-AP_IT.jsonld",
    ROOT / "docs" / "ontologies" / "Transparency-AP_IT.jsonld",
]

# Transparency fields
TRANSPARENCY_FIELDS = [
    "obbligo",
    "soggetto_obbligato",
    "riferimento_normativo",
    "frequenza",
    "formato",
    "licenza",
    "sezione_amministrazione_trasparente",
]

# Helper functions per gestione path FAISS
def _faiss_bin_candidates():
    """Ritorna i path candidati per il file binario FAISS (con e senza estensione)"""
    return [Path(FAISS_PREFIX + ".faiss"), Path(FAISS_PREFIX)]

def _faiss_cfg_candidates():
    """Ritorna i path candidati per il file config FAISS"""
    return [Path(FAISS_PREFIX + ".json")]

def _pick_existing(paths):
    """Ritorna il primo path esistente dalla lista, o None"""
    for p in paths:
        if p.exists():
            return p
    return None
