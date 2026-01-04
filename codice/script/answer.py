"""
Modulo per generazione risposta via LLM (Gemma)
"""
import re
import json
import difflib
import unicodedata
from pathlib import Path
from typing import List, Dict, Tuple

import requests
from haystack import Document
from haystack.nodes import EmbeddingRetriever

from .config import API_KEY, GEMMA_URL, TOP_K
from .retrieval import hybrid_retrieve


# ============ Prompt engineering ============
PROMPT_OBBLIGHI = (
    "Sei un assistente per la PA italiana. Spiega in italiano (livello B2) gli obblighi "
    "derivanti dai testi forniti. Rispondi in due parti:\n\n"

    "NOTA IMPORTANTE: Le Linee Guida AgID specificano i formati aperti (es. CSV/JSON) e le licenze "
    "(es. CC-BY, IODL) da utilizzare quando la norma non li cita esplicitamente.\n\n"

    "1) RISPOSTA SEMPLICE: una spiegazione chiara e sintetica per un funzionario PA.\n"
    "   Usa questo schema inline (tutto in un paragrafo fluido):\n"
    "   - **Cosa pubblicare**: [descrizione + citazione [n]]\n"
    "   - **Formato**: [CSV/JSON/RDF o 'non specificato']\n"
    "   - **Frequenza**: [trimestrale/annuale o 'non specificato']\n"
    "   - **Licenza**: [IODL/CC-BY o 'non specificato']\n\n"

    "   Poi aggiungi:\n"
    "   ### Riferimenti\n"
    "   - [n] NOMEFILE (chunk X)\n\n"

    "2) JSON STRUTTURATO: estrai un elenco di obblighi come JSON, con schema:\n"
    "   [{\n"
    "     'riferimento_normativo': str,\n"
    "     'soggetto_obbligato': str,\n"
    "     'oggetto_da_pubblicare': str,\n"
    "     'formato_richiesto': str,\n"
    "     'scadenza_aggiornamento': str,\n"
    "     'licenza': str,\n"
    "     'sezione_amministrazione_trasparente': str | null,\n"
    "     'fonte_normativa_akn': str | null,\n"
    "     'fonte_linee_guida': str | null,\n"
    "     'trapit_obligation_iri': str | null,\n"
    "     'trapit_resource_iri': str | null,\n"
    "     'trapit_activity_iri': str | null,\n"
    "     'trapit_subject_iri': str | null,\n"
    "     'esempi_buone_pratiche': [str],\n"
    "     'citazioni': [ { 'n': int } ]\n"
    "   }]\n\n"

    "REGOLE:\n"
    "- Se l'informazione non è presente, scrivi 'non specificato'\n"
    "- Se vedi 'formato aperto' o 'machine readable', deduci CSV/JSON/XML/RDF\n"
    "- Se vedi 'licenza aperta' o 'riuso', scegli IODL/CC-BY/CC0\n"
    "- Cita sempre le fonti usando [n] dalla MAPPA RIFERIMENTI\n"
    "- Se la domanda è fuori contesto PA, rispondi: 'La domanda non rientra nell'ambito della trasparenza PA.'\n"
)


# ============ Input sanitization ============
def sanitize_input(text: str, max_len: int = 500) -> str:
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"[\u200B-\u200F\u202A-\u202E\u2066-\u2069]", "", text)
    text = text[:max_len]
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ============ Question validation ============
_WHITELIST_MIN = re.compile(
    r"\b("
    r"piao|ptpct|pna|rpct|anac|oiv|"
    r"accesso\s+civico|foia|"
    r"gdpr|privacy|"
    r"curriculum|c\.?\s?v\.?|cv|consulent[ei]|incaric[io]i?|codice\s*fiscale|iban|"
    r"segnalazion[ei]|irregolar|"
    r"amministrazione\s+trasparente|trasparenza|d\.?\s*lgs\.?\s*33"
    r")\b",
    re.IGNORECASE,
)

STRONG_SIGNALS = [
    r"\b(d\.?\s*lgs\.?|decreto\s+legislativo)\s*33",
    r"\bart\.?\s*\d+",
    r"\bamministrazione\s+trasparente\b",
    r"\bobblig[hi]?\s+(di\s+)?pubblicazione\b",
    r"\b(dcat|rdf|json-?ld)\b",
    r"\b(iodl|cc-?by)\b",
    r"\bopen\s+data\b",
    r"\btrasparenza\b",
]

OFF_TOPIC_SIGNALS = [
    r"\bcapital[ei]\b.*\b(francia|germania|spagna)",
    r"\bdenaro\s+pubblico\b.*\btracciare\b",
    r"\bgdpr\b(?!.*italia)",
    r"\blegge\s+di\s+bilancio\b",
]


def validate_question_relevance(question: str) -> tuple[bool, str]:
    q_low = question.lower()

    if _WHITELIST_MIN.search(q_low):
        return True, "whitelist_min"

    for pattern in STRONG_SIGNALS:
        if re.search(pattern, q_low):
            return True, "strong_signal"

    for pattern in OFF_TOPIC_SIGNALS:
        if re.search(pattern, q_low):
            return False, "off_topic"

    return True, "assumed_relevant"


# ============ Citation helpers ============
def _build_citation_map(docs: List[Document]):
    cmap = {}
    order = []
    n = 1
    for d in docs:
        src = (d.meta or {}).get("source", "?")
        chk = int((d.meta or {}).get("chunk_id", 0))
        key = (src, chk)
        if key not in cmap:
            cmap[key] = n
            order.append((n, src, chk))
            n += 1
    return cmap, order


def _render_references_list(order) -> str:
    lines = []
    for n, src, chk in order:
        lines.append(f"[{n}] {Path(src).name} (chunk {chk})")
    return "\n".join(lines)


# ============ Context building ============
def build_context(docs: List[Document]) -> str:
    ctx_parts: List[str] = []
    for d in docs:
        head = f"[SOURCE={d.meta.get('source')} | CHUNK={d.meta.get('chunk_id')}]"
        ctx_parts.append(head + "\n" + d.content)
    return "\n\n---\n\n".join(ctx_parts)


# ============ LLM call ============
def call_gemma(question: str, context: str) -> str:
    if not API_KEY:
        return "API_KEY mancante (.env)"

    MAX_CTX = 8000
    if len(context) > MAX_CTX:
        context = context[:MAX_CTX] + "\n\n[Contesto troncato]"

    header = {"Content-Type": "application/json"}
    body = {
        "contents": [
            {
                "parts": [
                    {
                        "text": f"Contesto:\n{context}\n\nDomanda: {question}\n\n{PROMPT_OBBLIGHI}"
                    }
                ]
            }
        ],
        "generationConfig": {
            "maxOutputTokens": 900,
            "temperature": 0.2,
            "topP": 0.9
        }
    }

    attempts = 4
    backoff = 1.0
    for i in range(attempts):
        try:
            r = requests.post(GEMMA_URL, params={"key": API_KEY}, json=body, headers=header, timeout=60)
            status = r.status_code
            if status == 200:
                resp = r.json()
                try:
                    return resp["candidates"][0]["content"]["parts"][0]["text"]
                except Exception:
                    return json.dumps(resp, ensure_ascii=False)

            if status in (429, 500, 502, 503, 504):
                if i < attempts - 1:
                    import time as _t
                    _t.sleep(backoff)
                    backoff *= 2
                    continue
                return f"Gemma API {status}: {r.text}"

            return f"Gemma API {status}: {r.text}"

        except requests.RequestException as e:
            if i < attempts - 1:
                import time as _t
                _t.sleep(backoff)
                backoff *= 2
                continue
            return f"Errore di rete verso Gemma API: {e}"


# ============ Response validation ============
def validate_llm_response(answer: str, question: str) -> tuple[bool, str]:
    if not answer or not isinstance(answer, str):
        return False, "Errore: risposta vuota o non valida."

    answer_low = answer.lower().strip()
    question_low = question.lower().strip()

    similarity = difflib.SequenceMatcher(None, answer_low[:200], question_low).ratio()

    if similarity > 0.7:
        return False, (
            "Mi dispiace, non ho trovato informazioni specifiche su questo tema "
            "nei documenti normativi a mia disposizione.\n\n"
            "Questo potrebbe significare:\n"
            "• L'argomento non tratta del decreto trasparenza\n"
            "• Potrebbe essere regolato da normative secondarie non presenti\n"
            "• La terminologia usata non corrisponde a quella tecnica\n\n"
            "Prova a riformulare la domanda con più contesto."
        )

    has_citations = re.search(r'\[\d+\]', answer)
    has_content = any(m in answer_low for m in [
        "cosa pubblicare", "formato", "frequenza", "licenza",
        "riferimento", "obbligo"
    ])

    if len(answer) < 150 and not (has_citations or has_content):
        return False, (
            "Mi dispiace, non sono riuscito a fornire una risposta completa.\n\n"
            "Prova a:\n"
            "• Riformulare in modo più specifico\n"
            "• Citare un articolo (es. 'art. 15 del D.Lgs. 33/2013')\n"
            "• Chiedere di un obbligo specifico di pubblicazione\n\n"
            "Esempio: 'Cosa devo pubblicare per l'art. 15?'"
        )

    return True, answer


# ============ Answer enrichment ============
def _has_section(text: str, key: str) -> bool:
    low = (text or "").lower()
    pats = {
        "cosa": r"\b(cosa\s+pubblicare|oggetto|contenuti\s+minimi)\b",
        "formato": r"\b(formato|formati|open\s*data|machine\s*readable|dcat)\b",
        "frequenza": r"\b(frequenza|aggiornamento|ogni\s+quanto|periodic\w+)\b",
        "licenza": r"\b(licenza|riuso|riutilizz\w+|cc-?by|iodl|cc0)\b",
    }
    rx = pats.get(key)
    return re.search(rx, low) is not None if rx else False


def enrich_answer(answer: str, enable: bool = True) -> str:
    if not enable or not answer or "### Riferimenti" not in answer:
        return answer

    body, refs = answer.split("### Riferimenti", 1)

    add = []
    if not _has_section(body, "formato"):
        add.append("**Formato**: Se non specificato, si intende formato aperto e leggibile da macchina (es. CSV/JSON).")
    if not _has_section(body, "licenza"):
        add.append("**Licenza**: Se non specificata, si raccomanda una licenza aperta (es. IODL 2.0 o CC-BY 4.0).")
    if not _has_section(body, "frequenza"):
        add.append("**Frequenza**: Non specificata; verificare la normativa di riferimento.")

    if not add:
        return answer

    body = body.rstrip() + ("\n" if not body.endswith("\n") else "") + "\n".join(add) + "\n\n"
    return body + "### Riferimenti" + refs


# ============ Main ask function ============
def ask(
    question: str,
    retriever: EmbeddingRetriever,
    document_store=None,
    *,
    top_k: int = TOP_K,
    enable_enrichment: bool = True
) -> str:
    # Sanitizzazione
    orig_question = question or ""
    question = sanitize_input(orig_question)
    if not question:
        return "Mi dispiace, la domanda risulta vuota o non valida."

    # Validazione pertinenza
    is_relevant, reason = validate_question_relevance(question)

    if not is_relevant:
        return (
            "Mi dispiace, questa domanda non rientra nel mio ambito di competenza.\n\n"
            "Sono specializzato in:\n"
            "• Obblighi di trasparenza (D.Lgs. 33/2013)\n"
            "• Open data e formati per la PA italiana\n"
            "• Pubblicazioni su Amministrazione Trasparente\n\n"
            "Hai domande su questi temi?"
        )

    # Retrieval
    final_docs = hybrid_retrieve(question, retriever, top_k=top_k)

    # Build context con citation map
    cmap, order = _build_citation_map(final_docs)
    context = build_context(final_docs)
    refs_block = _render_references_list(order)
    context_with_refs = (
        context +
        "\n\nMAPPA RIFERIMENTI (usa solo i numeri [n] che citerai):\n" +
        refs_block
    )

    if reason == "assumed_relevant":
        context_with_refs = (
            "⚠️ NOTA: Se il contesto non contiene informazioni pertinenti, "
            "dichiaralo esplicitamente invece di ripetere la domanda.\n\n" +
            context_with_refs
        )

    print(f"\nCONTEXT len={len(context_with_refs)} da {len(final_docs)} chunk\n")

    # LLM call
    answer_llm = call_gemma(question, context_with_refs)

    # Validazione risposta
    is_valid, answer_llm = validate_llm_response(answer_llm, question)

    if not is_valid:
        return answer_llm

    # Enrichment
    if enable_enrichment:
        answer_llm = enrich_answer(answer_llm)

    # Post-processing NOMEFILE
    try:
        _ref_map = {str(n): (Path(src).name, int(chk)) for n, src, chk in order}
        if isinstance(answer_llm, str) and "### Riferimenti" in answer_llm:
            body, refs = answer_llm.split("### Riferimenti", 1)

            def _swap_placeholder(m):
                n = m.group(1)
                fallback_chunk = m.group(2)
                fname, chk = _ref_map.get(n, ("NOMEFILE", fallback_chunk))
                return f"- [{n}] {fname} (chunk {chk})"

            refs = re.sub(
                r"-\s*\[(\d+)\]\s*NOMEFILE\s*\(chunk\s*(\d+)\)",
                _swap_placeholder,
                refs,
            )

            answer_llm = body + "### Riferimenti" + refs
    except Exception:
        pass

    return answer_llm
