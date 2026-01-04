"""
NormaXplain - Sistema RAG per trasparenza PA italiana
"""

from .config import (
    DOCS_DIR,
    VAR_DIR,
    EMBEDDING_MODEL,
    EMBEDDING_DIM,
    TOP_K,
)

from .ontology import load_transparency_jsonld

from .ingest import (
    ingest_documents,
    load_document_store_for_ask,
)

from .retrieval import (
    hybrid_retrieve,
    rerank_passages,
)

from .answer import (
    ask,
    validate_question_relevance,
)

__version__ = "12.0.0"
__all__ = [
    "DOCS_DIR",
    "VAR_DIR",
    "EMBEDDING_MODEL",
    "TOP_K",
    "load_transparency_jsonld",
    "ingest_documents",
    "load_document_store_for_ask",
    "hybrid_retrieve",
    "rerank_passages",
    "ask",
    "validate_question_relevance",
]
