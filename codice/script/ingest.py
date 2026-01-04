"""
Modulo per indicizzazione documenti (FAISS + BM25)
"""
import json
import hashlib
import re
import math
from pathlib import Path
from typing import Dict, List, Tuple
from dataclasses import dataclass, asdict
from xml.etree import ElementTree as ET

import pytesseract
from pdf2image import convert_from_path
from pdfminer.high_level import extract_text as pdfminer_extract
import fitz  # PyMuPDF
from docx import Document as DocxDocument
from PIL import Image

from haystack.document_stores import FAISSDocumentStore
from haystack.nodes import EmbeddingRetriever
from haystack import Document
from sentence_transformers import SentenceTransformer

from .config import (
    DOCS_DIR, VAR_DIR, FAISS_PREFIX, SQLITE_PATH, SQLITE_URL,
    PROCESSED_FILES_JSON, BM25_INDEX_PATH,
    EMBEDDING_MODEL, EMBEDDING_DIM, TOP_K,
    CHUNK_SIZE, CHUNK_OVERLAP, SUPPORTED_EXT,
    _faiss_bin_candidates, _faiss_cfg_candidates, _pick_existing,
    BM25_K1, BM25_B,
)
from .ontology import attach_trapit_iris, infer_agid_hints, canon_fmt, canon_lic


# ============ E5 Retriever con prefissi ============
class E5EmbeddingRetriever(EmbeddingRetriever):
    def __init__(self, *args, **kwargs):
        kwargs["model_format"] = "sentence_transformers"
        super().__init__(*args, **kwargs)
        self.model_format = "sentence_transformers"
        if hasattr(self, "embedding_encoder"):
            self.embedding_encoder = None
        self.embedding_model = SentenceTransformer(EMBEDDING_MODEL)

    def embed_queries(self, queries):
        texts = [f"query: {q}" for q in queries]
        return self.embedding_model.encode(texts, normalize_embeddings=True)

    def embed_documents(self, docs):
        contents = []
        for d in docs:
            if hasattr(d, "content"):
                contents.append(d.content or "")
            else:
                contents.append(str(d))
        texts = [f"passage: {t}" for t in contents]
        return self.embedding_model.encode(texts, normalize_embeddings=True)


# ============ Utility ============
def file_hash(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def load_processed() -> Dict[str, str]:
    if PROCESSED_FILES_JSON.exists():
        try:
            data = json.loads(PROCESSED_FILES_JSON.read_text("utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}
    return {}


def save_processed(d: Dict[str, str]) -> None:
    PROCESSED_FILES_JSON.write_text(json.dumps(d, ensure_ascii=False, indent=2), "utf-8")


# ============ Document loaders ============
def read_txt(p: Path) -> str:
    try:
        return p.read_text("utf-8", errors="ignore")
    except Exception:
        return p.read_text(errors="ignore")


def read_docx(p: Path) -> str:
    try:
        doc = DocxDocument(str(p))
        return "\n".join(para.text for para in doc.paragraphs)
    except Exception as e:
        print(f"Errore DOCX {p}: {e}")
        return ""


def read_pdf(p: Path) -> str:
    # 1) pdfminer
    try:
        text = pdfminer_extract(str(p))
        if text and text.strip():
            return text
    except Exception as e:
        print(f"pdfminer errore {p}: {e}")
    # 2) PyMuPDF + Tesseract
    out: List[str] = []
    try:
        pdf = fitz.open(str(p))
        for page in pdf:
            pix = page.get_pixmap()
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            out.append(pytesseract.image_to_string(img, lang="ita"))
        pdf.close()
        if any(s.strip() for s in out):
            return "\n".join(out)
    except Exception as e:
        print(f"PyMuPDF OCR errore {p}: {e}")
    # 3) pdf2image fallback
    try:
        images = convert_from_path(str(p))
        return "\n".join(pytesseract.image_to_string(img, lang="ita") for img in images)
    except Exception as e:
        print(f"pdf2image OCR errore {p}: {e}")
        return ""


def read_image(p: Path) -> str:
    try:
        return pytesseract.image_to_string(Image.open(str(p)), lang="ita")
    except Exception as e:
        print(f"OCR immagine errore {p}: {e}")
        return ""


def read_akn(p: Path) -> str:
    try:
        tree = ET.parse(str(p))
        root = tree.getroot()
        texts = []
        for elem in root.iter():
            if elem.text and elem.text.strip():
                texts.append(elem.text.strip())
        return "\n".join(texts)
    except Exception as e:
        print(f"Errore lettura Akoma Ntoso {p}: {e}")
        return ""


# ============ Parsing e chunking ============
_ART_HDR = re.compile(r"^\s*(Art\.?|Articolo)\s*(\d+[a-z\-]*|\d+\s*(bis|ter|quater)?)\b[.:\- ]?", re.IGNORECASE)
AGID_HEADINGS = re.compile(r"^(?:FORMATO|FORMATI|LICENZA|RIUSO|RIUTILIZZO|DCAT|METADATI)\b", re.IGNORECASE)


@dataclass
class TransparencyMeta:
    obbligo: str = ""
    soggetto_obbligato: str = ""
    riferimento_normativo: str = ""
    frequenza: str = ""
    formato: str = ""
    licenza: str = ""
    sezione_amministrazione_trasparente: str = ""

    def to_dict(self):
        return {k: v for k, v in asdict(self).items() if v}


KEYWORDS_OBBLIGHI = [
    (r"incarich[io] | consulenz[ae]", "Incarichi di collaborazione/consulenza"),
    (r"curriculum|c\.\s?v\.|cv", "Pubblicazione CV"),
    (r"compens[oi]", "Pubblicazione compensi"),
    (r"band[oi] | selezion[ei]", "Procedure di selezione"),
]

KEYWORDS_SOGGETTO = [
    (r"\bpubbliche? amministrazion[ei]\b", "Pubblica amministrazione"),
    (r"\bsociet[aà] a controllo pubblico\b", "Società a controllo pubblico"),
]

KEYWORDS_FREQUENZA = [
    (r"\btrimestral[ei]\b", "Trimestrale"),
    (r"\bmensil[ei]\b", "Mensile"),
    (r"\bannuale\b|\bannui\b", "Annuale"),
]

KEYWORDS_FORMATI = [
    (r"open data|csv|json", "Open Data/CSV/JSON"),
    (r"pdf|pdf/a", "PDF/PDF-A"),
]

KEYWORDS_LICENZA = [
    (r"cc-?by|creative\s+commons", "CC-BY"),
    (r"iodl", "IODL"),
]


def _infer_from_text(txt: str) -> TransparencyMeta:
    m = TransparencyMeta()
    low = txt.lower()
    for pat, val in KEYWORDS_OBBLIGHI:
        if re.search(pat, low):
            m.obbligo = m.obbligo or val
            break
    for pat, val in KEYWORDS_SOGGETTO:
        if re.search(pat, low):
            m.soggetto_obbligato = m.soggetto_obbligato or val
            break
    for pat, val in KEYWORDS_FREQUENZA:
        if re.search(pat, low):
            m.frequenza = m.frequenza or val
            break
    for pat, val in KEYWORDS_FORMATI:
        if re.search(pat, low):
            m.formato = m.formato or val
            break
    for pat, val in KEYWORDS_LICENZA:
        if re.search(pat, low):
            m.licenza = m.licenza or val
            break
    return m


def _infer_source_type(p: Path) -> str:
    low = str(p).lower()
    if ".akn" in low or ".xml" in low or "normattiva" in low:
        return "norma_akn"
    if "agid" in low or "linee_guida" in low:
        return "agid_linee_guida"
    if "eu" in low or "directive" in low or "direttiva" in low:
        return "eu_directive"
    return "generic"


def parse_akn_sections(p: Path) -> List[Tuple[str, dict]]:
    try:
        tree = ET.parse(str(p))
        root = tree.getroot()
        ns = {}
        if root.tag.startswith("{"):
            ns_uri = root.tag.split("}")[0].strip("{")
            ns = {"akn": ns_uri}

        atto_sigla = ""; frbr_val = ""; frbr_uri = ""
        try:
            frbr_work = root.find('.//akn:FRBRWork', ns) if ns else None
            frbr_this = frbr_work.find('akn:FRBRthis', ns) if frbr_work is not None else None
            frbr_uri_el = frbr_work.find('akn:FRBRuri', ns) if frbr_work is not None else None
            if frbr_this is not None:
                frbr_val = frbr_this.attrib.get('value', '') or ''
                m_act = re.search(r"(d\.?\s*lgs\.?|decreto\s+legislativo)\s*\D*(\d+)\s*/\s*(\d{4})", frbr_val, re.IGNORECASE)
                if m_act:
                    atto_sigla = f"D.Lgs. {m_act.group(2)}/{m_act.group(3)}"
                else:
                    m_alt = re.search(r"(\d+)\s*/\s*(\d{4})", frbr_val)
                    if m_alt:
                        atto_sigla = f"D.Lgs. {m_alt.group(1)}/{m_alt.group(2)}"
            if frbr_uri_el is not None:
                frbr_uri = frbr_uri_el.attrib.get('value', '') or ''
        except Exception:
            pass

        articles = root.findall('.//akn:article', ns) if ns else root.findall('.//article')
        out: List[Tuple[str, dict]] = []

        if articles:
            for art in articles:
                num = art.get('eId') or art.get('eid') or ''
                num = re.sub(r"^.*?art", "art", num, flags=re.IGNORECASE) if num else ''
                parts = []
                for elem in art.iter():
                    if elem.text and elem.text.strip():
                        parts.append(elem.text.strip())
                text = "\n".join(parts)

                hdr = ""
                for line in text.splitlines()[:3]:
                    m = _ART_HDR.search(line)
                    if m:
                        hdr = f"Art. {m.group(2)}"
                        break
                if not hdr and num:
                    m = re.search(r"(\d+[a-z\-]*|\d+\s*(bis|ter|quater)?)", num, re.IGNORECASE)
                    if m:
                        hdr = f"Art. {m.group(1).replace(' ', '-')}"

                articolo_num = ""
                if hdr:
                    mnum = re.search(r"(\d+[a-z\-]*|\d+\s*(bis|ter|quater)?)", hdr, re.IGNORECASE)
                    if mnum:
                        articolo_num = mnum.group(1).replace(' ', '-')

                comma_match = re.search(r"\bcomma\s+(\d+)\b", text, re.IGNORECASE)
                lettera_match = re.search(r"\bletter[aa]?\s*([a-z]\))\b", text, re.IGNORECASE)

                seed = {
                    "riferimento_normativo": hdr,
                    "articolo_num": articolo_num,
                    "comma": comma_match.group(1) if comma_match else "",
                    "lettera": lettera_match.group(1) if lettera_match else "",
                    "atto_sigla": atto_sigla,
                    "frbr_this": frbr_val,
                    "frbr_uri": frbr_uri,
                    "source_type": "norma_akn",
                }
                out.append((text, seed))
            return out

        # Fallback: whole document
        texts = []
        for elem in root.iter():
            if elem.text and elem.text.strip():
                texts.append(elem.text.strip())
        blob = "\n".join(texts)
        return [(blob, {})]
    except Exception as e:
        print(f"AKN parse fallita {p}: {e}")
        return [(read_akn(p), {})]


def split_pdf_into_sections(raw: str) -> List[Tuple[str, dict]]:
    if not raw.strip():
        return []
    lines = raw.splitlines()
    sections: List[Tuple[str, dict]] = []
    buf: List[str] = []
    current_meta: dict = {}

    def flush():
        if buf:
            txt = "\n".join(buf).strip()
            if txt:
                sections.append((txt, current_meta.copy()))

    for ln in lines:
        m = _ART_HDR.match(ln)
        if m:
            flush()
            buf = []
            art = f"Art. {m.group(2).replace(' ', '-')}"
            current_meta = {"riferimento_normativo": art, "source_type": "generic"}
        buf.append(ln)
    flush()

    if not sections:
        return [(raw, {})]
    return sections


def split_agid_on_headings(raw: str) -> List[Tuple[str, dict]]:
    if not raw.strip():
        return []
    sections: List[Tuple[str, dict]] = []
    buf: List[str] = []
    current_meta: dict = {"source_type": "agid_linee_guida"}

    def flush():
        if buf:
            txt = "\n".join(buf).strip()
            if txt:
                sections.append((txt, current_meta.copy()))

    for line in raw.splitlines():
        if AGID_HEADINGS.match(line.strip()):
            flush()
            buf = []
        buf.append(line)
    flush()

    return sections if sections else [(raw, {"source_type": "agid_linee_guida"})]


def chunk_text(text: str, *, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    chunks: List[str] = []
    i = 0
    step = max(1, size - overlap)
    while i < len(text):
        chunk = text[i : i + size]
        if chunk.strip():
            chunks.append(chunk)
        i += step
    return chunks


# ============ Document Store ============
def get_document_store() -> FAISSDocumentStore:
    faiss_bin = _pick_existing(_faiss_bin_candidates())
    faiss_cfg = _pick_existing(_faiss_cfg_candidates())
    sqlite_db = SQLITE_PATH

    def _new_store() -> FAISSDocumentStore:
        return FAISSDocumentStore(
            sql_url=SQLITE_URL,
            faiss_index_factory_str="Flat",
            embedding_dim=EMBEDDING_DIM,
        )

    if faiss_bin and faiss_cfg and sqlite_db.exists():
        try:
            print("Carico indice FAISS esistente…")
            return FAISSDocumentStore.load(FAISS_PREFIX)
        except ValueError as e:
            print(f"Indice incoerente: {e}. Ricostruisco da zero…")
        except Exception as e:
            print(f"Caricamento indice fallito: {e}. Ricostruisco…")

    for p in _faiss_bin_candidates() + _faiss_cfg_candidates() + [sqlite_db]:
        try:
            p.unlink(missing_ok=True)
        except Exception:
            pass
    print("Creo nuovo indice FAISS…")
    return _new_store()


# ============ BM25 Index ============
_token_pattern = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ0-9_]+", re.UNICODE)

def _tokenize(text: str):
    return [t.lower() for t in _token_pattern.findall(text or "")]


def _build_bm25_index(document_store: FAISSDocumentStore):
    docs = document_store.get_all_documents(return_embedding=False)
    doc_entries = {}
    df = {}
    doc_lengths = {}
    N = 0

    for d in docs:
        meta = d.meta or {}
        key = f"{meta.get('source','')}#{meta.get('chunk_id', meta.get('id', '0'))}"
        tokens = _tokenize(d.content or "")
        if not tokens:
            continue
        N += 1
        tf = {}
        for tok in tokens:
            tf[tok] = tf.get(tok, 0) + 1
        for tok in tf.keys():
            df[tok] = df.get(tok, 0) + 1
        doc_entries[key] = {
            "tf": tf,
            "len": len(tokens),
            "meta": {"source": meta.get("source",""), "chunk_id": meta.get("chunk_id", 0)},
            "content": d.content or ""
        }
        doc_lengths[key] = len(tokens)

    avgdl = (sum(doc_lengths.values()) / max(1, len(doc_lengths))) if doc_lengths else 0.0
    index = {"df": df, "N": N, "avgdl": avgdl, "docs": doc_entries}
    BM25_INDEX_PATH.write_text(json.dumps(index), encoding="utf-8")
    return index


# ============ Ingest principale ============
def load_and_preprocess(dir_path: Path) -> Tuple[List[Document], Dict[str, str]]:
    processed = load_processed()
    updated: Dict[str, str] = {}
    documents: List[Document] = []
    total_files = 0
    supported_files = 0

    for p in sorted(dir_path.rglob("*")):
        if not p.is_file():
            continue
        total_files += 1
        if p.suffix.lower() not in SUPPORTED_EXT:
            continue
        supported_files += 1

        h = file_hash(p)
        updated[str(p)] = h
        if processed.get(str(p)) == h:
            continue

        sections: List[Tuple[str, dict]]
        if p.suffix.lower() == ".pdf":
            raw = read_pdf(p)
            if not raw.strip():
                print(f"Nessun testo estratto da {p}")
                continue
            if "agid" in str(p).lower() or "linee_guida" in str(p).lower():
                sections = split_agid_on_headings(raw)
            else:
                sections = split_pdf_into_sections(raw)
        elif p.suffix.lower() == ".docx":
            raw = read_docx(p)
            if not raw.strip():
                print(f"Nessun testo estratto da {p}")
                continue
            sections = [(raw, {})]
        elif p.suffix.lower() in {".png", ".jpg", ".jpeg"}:
            raw = read_image(p)
            if not raw.strip():
                print(f"Nessun testo estratto da {p}")
                continue
            sections = [(raw, {})]
        elif p.suffix.lower() in {".xml", ".akn"}:
            sections = parse_akn_sections(p)
        else:
            raw = read_txt(p)
            if not raw.strip():
                print(f"Nessun testo estratto da {p}")
                continue
            sections = [(raw, {})]

        local_chunk_id = 0
        for sec_text, seed_meta in sections:
            chunks = chunk_text(sec_text)
            for ch in chunks:
                inferred = _infer_from_text(ch).to_dict()
                meta = {
                    "source": str(p.resolve()),
                    "name": p.name,
                    "hash": h,
                    "ext": p.suffix.lower(),
                    "chunk_id": local_chunk_id,
                    "source_type": _infer_source_type(p),
                }
                if seed_meta:
                    meta.update(seed_meta)
                if inferred:
                    meta.update(inferred)
                if "source_type" not in meta:
                    meta["source_type"] = _infer_source_type(p)

                # AgID enrichment
                if meta.get("source_type") == "agid_linee_guida":
                    agid = infer_agid_hints(ch)
                    if agid:
                        if agid.get("formato"):
                            agid["formato"] = canon_fmt(agid["formato"])
                        if agid.get("licenza"):
                            agid["licenza"] = canon_lic(agid["licenza"])
                        meta.update({k: v for k, v in agid.items() if v})

                # Ontology IRIs
                attach_trapit_iris(meta)
                documents.append(Document(content=ch, meta=meta))
                local_chunk_id += 1

    print(f"Docs: trovati {total_files} file, supportati {supported_files}. Nuovi/aggiornati chunk: {len(documents)}")
    return documents, updated


def ingest_documents(dir_path: Path = DOCS_DIR) -> Tuple[FAISSDocumentStore, E5EmbeddingRetriever]:
    dir_path.mkdir(exist_ok=True)
    document_store = get_document_store()
    retriever = E5EmbeddingRetriever(
        document_store=document_store,
        embedding_model=EMBEDDING_MODEL,
        model_format="sentence_transformers",
    )

    try:
        doc_count = document_store.get_document_count()
    except Exception:
        doc_count = 0
    if doc_count == 0 and PROCESSED_FILES_JSON.exists():
        try:
            PROCESSED_FILES_JSON.unlink(missing_ok=True)
            print("Indice vuoto: rimuovo processed_files.json e reindizzo tutto…")
        except Exception:
            pass

    new_docs, updated_processed = load_and_preprocess(dir_path)
    if new_docs:
        print(f"Scrivo {len(new_docs)} chunk…")
        document_store.write_documents(new_docs)
        print("Calcolo embeddings…")
        document_store.update_embeddings(retriever, batch_size=32)
        print("Salvo indice…")
        document_store.save(FAISS_PREFIX)
        save_processed(updated_processed)
    else:
        print("Nessun cambiamento nei documenti. Indice invariato.")

    try:
        _build_bm25_index(document_store)
        print("Indice BM25 aggiornato.")
    except Exception as e:
        print(f"BM25 non aggiornato: {e}")

    return document_store, retriever


def load_document_store_for_ask() -> tuple[FAISSDocumentStore, E5EmbeddingRetriever]:
    faiss_bin = _pick_existing(_faiss_bin_candidates())
    faiss_cfg = _pick_existing(_faiss_cfg_candidates())
    sqlite_db = SQLITE_PATH

    print("CARICO FAISS da:")
    print(f"  index:  {(faiss_bin or Path(FAISS_PREFIX + '.faiss')).resolve()}")
    print(f"  config: {(faiss_cfg or Path(FAISS_PREFIX + '.json')).resolve()}")
    print(f"  sqlite: {sqlite_db.resolve()}")

    try:
        document_store = FAISSDocumentStore.load(FAISS_PREFIX)
    except Exception as e:
        raise SystemExit(
            f"Impossibile caricare l'indice FAISS. Esegui prima: python cli.py ingest\nDettaglio: {e}"
        )

    retriever = E5EmbeddingRetriever(
        document_store=document_store,
        embedding_model=EMBEDDING_MODEL,
        model_format="sentence_transformers",
    )
    return document_store, retriever
