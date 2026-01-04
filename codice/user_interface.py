# streamlit2.py - FIXED VERSION
import sys
from pathlib import Path

# FIX: Aggiungi la directory root al PYTHONPATH
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

import json
import re
import streamlit as st

import script as nx
from script.config import (
    DOCS_DIR, PROCESSED_FILES_JSON, EMBEDDING_MODEL, RERANKER_MODEL,
    VAR_DIR, _faiss_bin_candidates, _faiss_cfg_candidates,
    SQLITE_PATH, PROCESSED_FILES_JSON as PROC_FILE
)

st.set_page_config(page_title="NormaXplain", page_icon="📘", layout="wide")

# ============ Stato condiviso ============
if "ds" not in st.session_state or "retriever" not in st.session_state:
    try:
        nx.load_transparency_jsonld()
        ds, retriever = nx.load_document_store_for_ask()
        st.session_state.ds = ds
        st.session_state.retriever = retriever
        st.session_state.top_k = nx.TOP_K
    except SystemExit as e:
        st.warning("⚠️ Indice FAISS non trovato. Esegui una ingest.")
        st.session_state.ds = None
        st.session_state.retriever = None
        st.session_state.top_k = nx.TOP_K

# ============ Sidebar ============
st.sidebar.header("⚙️ Impostazioni")

top_k = st.sidebar.slider(
    "Top-K - contesto della domanda",
    min_value=5, max_value=40,
    value=st.session_state.get("top_k", 10),
    step=1
)
st.session_state.top_k = top_k

enable_enrichment = st.sidebar.checkbox("🔧 Enrichment risposta", value=True)

st.sidebar.markdown("---")
st.sidebar.subheader("🔥 Gestione Indice")

col_ing1, col_ing2 = st.sidebar.columns(2)

with col_ing1:
    if st.button("Reindex", help="Cancella indici e ricostruisce da zero"):
        for p in _faiss_bin_candidates() + _faiss_cfg_candidates() + [SQLITE_PATH, PROC_FILE]:
            try:
                p.unlink(missing_ok=True)
            except Exception:
                pass
        st.success("✅ Reindex completato. Ora fai Ingest.")

with col_ing2:
    if st.button("Ingest", help="Indicizza/aggiorna i documenti in ./docs"):
        with st.spinner("🔄 Indicizzazione in corso..."):
            try:
                nx.load_transparency_jsonld()
                ds, retr = nx.ingest_documents(DOCS_DIR)
                st.session_state.ds = ds
                st.session_state.retriever = retr
                st.success("✅ Ingest completata!")
            except Exception as e:
                st.error(f"❌ Errore durante ingest: {e}")

st.sidebar.markdown("---")
st.sidebar.caption(
    "📂 Docs: metti AKN/PDF/LG AgID in `./docs/`\n\n"
    "🧬 Ontologia: Transparency JSON-LD in `./ontologies/` o `./docs/ontologies/`"
)

# ============ Corpo principale ============
st.title("📘 NormaXplain")
st.markdown("*Sistema RAG per trasparenza PA italiana*")

with st.expander("ℹ️ Come funziona"):
    st.write(
        "✅ **Retrieval ibrido**: FAISS (E5) + BM25 + Reranker\n\n"
        "✅ **Pairing intelligente**: Norma AKN ↔ Linee guida AgID\n\n"
        "✅ **Metadati ricchi**: FRBR, DCAT (formato/licenza), Transparency-AP_IT (IRI)\n\n"
        "✅ **Validazione**: Input sanitization + relevance check + response validation"
    )

# ============ Query interface ============
st.markdown("---")
q = st.text_input(
    "💬 Domanda",
    placeholder='es. "In che formato si pubblicano i dati ex art. 15?"'
)

ask_col1, ask_col2 = st.columns([1, 2])

with ask_col1:
    run = st.button("🚀 Chiedi", type="primary")

with ask_col2:
    show_context = st.checkbox("🔍 Mostra contesto (chunk e fonti)", value=False)

if run:
    if not st.session_state.retriever or not st.session_state.ds:
        st.error("❌ Indice non caricato. Esegui Ingest (sidebar).")
    else:
        with st.spinner("⏳ Recupero e generazione risposta..."):
            try:
                answer = nx.ask(
                    q,
                    st.session_state.retriever,
                    document_store=st.session_state.ds,
                    top_k=st.session_state.top_k,
                    enable_enrichment=enable_enrichment
                )
            except Exception as e:
                st.exception(e)
                answer = None

        if not answer:
            st.warning("⚠️ Nessuna risposta generata.")
        else:
            # Mostra risposta
            st.subheader("✅ Risposta")
            st.markdown(answer)

            # Estrai eventuale JSON dalla risposta
            m = re.search(r"```json\s*(\[.*?\])\s*```", answer, flags=re.S)
            if not m:
                m = re.search(r"(\[\s*\{.*?\}\s*\])", answer, flags=re.S)
            if m:
                try:
                    payload = json.loads(m.group(1))
                    st.subheader("🧾 Estratti strutturati")
                    st.json(payload)
                except Exception:
                    pass

            # Mostra contesto se richiesto
            if show_context:
                st.markdown("---")
                st.subheader("🔍 Contesto utilizzato")
                docs = nx.hybrid_retrieve(
                    q,
                    st.session_state.retriever,
                    top_k=st.session_state.top_k
                )
                for i, doc in enumerate(docs, 1):
                    meta = doc.meta or {}
                    with st.expander(f"[{i}] {Path(meta.get('source', '?')).name} (chunk {meta.get('chunk_id', 0)})"):
                        st.text(doc.content)

# ============ Diagnostica ============
st.markdown("---")
st.subheader("🔧 Diagnostica rapida")

with st.expander("📊 Info sistema"):
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("📂 Docs dir", str(DOCS_DIR))
    with c2:
        st.metric("💾 Var dir", str(VAR_DIR))
    with c3:
        st.metric("🧠 Embedding", EMBEDDING_MODEL.split("/")[-1])
    with c4:
        st.metric("🎯 Reranker", RERANKER_MODEL.split("/")[-1])

# File indicizzati
if PROCESSED_FILES_JSON.exists():
    try:
        data = json.loads(PROCESSED_FILES_JSON.read_text("utf-8"))
        with st.expander(f"📄 File indicizzati ({len(data)})"):
            for fpath, fhash in list(data.items())[:10]:
                st.text(f"• {Path(fpath).name} → {fhash[:8]}...")
            if len(data) > 10:
                st.caption(f"... e altri {len(data) - 10} file")
    except Exception:
        pass

# ============ Footer ============
st.markdown("---")
st.caption("🚀 NormaXplain v12.0 - Sistema RAG per trasparenza PA italiana")
