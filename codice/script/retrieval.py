"""
Modulo per retrieval ibrido (FAISS + BM25 + Reranking)
"""
import json
import math
import re
import difflib
from typing import List, Tuple

from haystack import Document
from haystack.nodes import EmbeddingRetriever
from sentence_transformers import CrossEncoder

from .config import (
    BM25_INDEX_PATH, BM25_K1, BM25_B, BM25_WEIGHT, DENSE_WEIGHT,
    RERANKER_MODEL, TOP_K
)

# ============ Reranker ============
_RERANKER = None

def _get_reranker():
    global _RERANKER
    if _RERANKER is None:
        try:
            _RERANKER = CrossEncoder(RERANKER_MODEL, max_length=512)
        except Exception as e:
            print(f"Reranker non disponibile ({e}). Procedo senza.")
            _RERANKER = False
    return _RERANKER


def rerank_passages(query: str, docs: List[Document], top_k: int = TOP_K) -> List[Document]:
    reranker = _get_reranker()
    if not reranker:
        return docs[:top_k]
    pairs = [(query, d.content if hasattr(d, "content") else str(d)) for d in docs]
    scores = reranker.predict(pairs)
    ranked = sorted(zip(docs, scores), key=lambda x: float(x[1]), reverse=True)
    return [d for d, _ in ranked[:top_k]]


# ============ BM25 ============
_token_pattern = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ0-9_]+", re.UNICODE)

def _tokenize(text: str):
    return [t.lower() for t in _token_pattern.findall(text or "")]


def _load_bm25_index():
    try:
        return json.loads(BM25_INDEX_PATH.read_text(encoding="utf-8"))
    except Exception:
        return None


def _bm25_score(query_tokens, doc_tf, doc_len, df, N, avgdl):
    score = 0.0
    for t in query_tokens:
        f = doc_tf.get(t, 0)
        if f == 0:
            continue
        n_q = df.get(t, 0)
        if n_q == 0:
            continue
        idf = math.log(1 + (N - n_q + 0.5) / (n_q + 0.5))
        denom = f + BM25_K1 * (1 - BM25_B + BM25_B * (doc_len / (avgdl or 1.0)))
        score += idf * (f * (BM25_K1 + 1)) / (denom or 1.0)
    return score


def bm25_search(question: str, top_k: int = TOP_K) -> List[Tuple[Document, float]]:
    index = _load_bm25_index()
    if not index:
        return []
    q_tokens = _tokenize(question)
    if not q_tokens:
        return []
    df = index["df"]
    N = index["N"]
    avgdl = index["avgdl"]
    docs = index["docs"]
    scored = []
    for key, entry in docs.items():
        s = _bm25_score(q_tokens, entry["tf"], entry["len"], df, N, avgdl)
        if s > 0:
            scored.append((key, s))
    if not scored:
        return []
    scored.sort(key=lambda x: x[1], reverse=True)
    out = []
    for key, s in scored[:top_k]:
        e = docs[key]
        out.append((
            Document(
                content=e["content"],
                meta={"source": e["meta"]["source"], "chunk_id": e["meta"]["chunk_id"]}
            ),
            float(s)
        ))
    return out


# ============ Fuzzy fallback ============
def fuzzy_fallback(question: str, top_k: int = TOP_K) -> List[Tuple[Document, float]]:
    index = _load_bm25_index()
    if not index:
        return []
    docs = index["docs"]
    scored = []
    for key, e in docs.items():
        r = difflib.SequenceMatcher(None, question.lower(), (e["content"] or "").lower()).ratio()
        if r > 0:
            scored.append((key, r))
    if not scored:
        return []
    scored.sort(key=lambda x: x[1], reverse=True)
    out = []
    for key, s in scored[:top_k]:
        e = docs[key]
        out.append((
            Document(
                content=e["content"],
                meta={"source": e["meta"]["source"], "chunk_id": e["meta"]["chunk_id"]}
            ),
            float(s)
        ))
    return out


# ============ Query expansion ============
_ART_PATTERN = re.compile(r"\bart\.?\s*(\d+[a-z\-]*|\d+\s*(bis|ter|quater)?)\b", re.IGNORECASE)
_ARTICOLO_PATTERN = re.compile(r"\barticolo\s+(\d+[a-z\-]*|\d+\s*(bis|ter|quater)?)\b", re.IGNORECASE)


def expand_query(q: str) -> str:
    m = _ART_PATTERN.search(q) or _ARTICOLO_PATTERN.search(q)
    if not m:
        return q
    num = m.group(1).strip().replace(" ", "-")
    extras = [
        f"articolo {num}",
        "decreto legislativo 33/2013",
        "trasparenza amministrativa",
    ]
    ql = q.lower()
    if any(t in ql for t in ("formato", "open data", "dcat", "licenza", "riuso", "riutilizzo")):
        extras += ["CSV", "JSON", "DCAT-AP IT", "CC-BY", "IODL", "licenza di riuso", "formato aperto", "machine readable"]
    for e in extras:
        if e.lower() not in q.lower():
            q += " " + e
    return q


# ============ Merge & diversification ============
def merge_adjacent_chunks(docs: List[Document], max_merged_len: int = 1800) -> List[Document]:
    grouped = {}
    for d in docs:
        src = d.meta.get("source","")
        grouped.setdefault(src, []).append(d)
    merged = []
    for src, lst in grouped.items():
        lst.sort(key=lambda d: int(d.meta.get("chunk_id", 0)))
        buf = []
        for d in lst:
            if not buf:
                buf = [d]
                continue
            prev = buf[-1]
            contiguous = (int(d.meta.get("chunk_id", 0)) - int(prev.meta.get("chunk_id", 0)) <= 1)
            if contiguous and len(prev.content) + len(d.content) <= max_merged_len:
                prev.content = prev.content.rstrip() + "\n" + d.content.lstrip()
            else:
                merged.append(buf[-1])
                buf = [d]
        if buf:
            merged.append(buf[-1])
    return merged


def mmr_diversify(docs: List[Document], k: int = 20) -> List[Document]:
    seen = set()
    out: List[Document] = []
    for d in docs:
        key = (d.meta.get("source",""), int(d.meta.get("chunk_id",0)) // 2)
        if key in seen:
            continue
        seen.add(key)
        out.append(d)
        if len(out) >= k:
            break
    return out


# ============ Meta-based boosting ============
META_BOOST_PATTERNS = [
    (re.compile(r"incarich|consulenz", re.IGNORECASE), lambda m: lambda d: 0.1 if (d.meta.get("obbligo") or "").lower().find("incaric")>=0 else 0.0),
    (re.compile(r"art\.?\s*(\d+[a-z\-]*|\d+\s*(bis|ter|quater)?)", re.IGNORECASE), lambda m: (lambda d, n=m.group(1).replace(' ', '-').lower(): 0.08 if (d.meta.get("riferimento_normativo") or "").lower().find(n)>=0 else 0.0)),
]


def meta_boost(question: str, d: Document) -> float:
    bonus = 0.0
    for pat, fn in META_BOOST_PATTERNS:
        m = pat.search(question)
        if m:
            try:
                add = fn(m)
                val = add(d) if callable(add) else 0.0
                bonus += float(val)
            except Exception:
                continue
    return min(bonus, 0.2)


# ============ Hybrid retrieval ============
def hybrid_retrieve(
    query: str,
    retriever: EmbeddingRetriever,
    top_k: int = TOP_K
) -> List[Document]:
    """Retrieval ibrido: dense + BM25 + fuzzy fallback + reranking"""
    q_retr = expand_query(query)

    # Dense retrieval
    dense_docs = retriever.retrieve(query=q_retr, top_k=top_k)

    # BM25
    bm25_pairs = bm25_search(q_retr, top_k=top_k)

    # Fuzzy fallback se BM25 vuoto
    fuzzy_pairs = []
    if not bm25_pairs:
        fuzzy_pairs = fuzzy_fallback(q_retr, top_k=top_k)

    # Combina risultati (deduplicazione semplice)
    all_docs = dense_docs + [d for d, _ in bm25_pairs] + [d for d, _ in fuzzy_pairs]
    seen = set()
    fused_docs = []
    for d in all_docs:
        key = (d.meta.get("source", ""), d.meta.get("chunk_id", 0))
        if key not in seen:
            fused_docs.append(d)
            seen.add(key)

    # Reranking
    try:
        final_docs = rerank_passages(q_retr, fused_docs, top_k=top_k)
    except Exception:
        final_docs = fused_docs[:top_k]

    # Diversificazione e merge
    final_docs = mmr_diversify(merge_adjacent_chunks(final_docs), k=top_k)

    return final_docs
