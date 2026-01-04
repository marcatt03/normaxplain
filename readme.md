# NormaXplain

NormaXplain è un'applicazione **Streamlit** con backend Python per l'esplorazione e il question answering su documenti normativi, legali e di policy.
Combina **estrazione testuale, retrieval ibrido (BM25 + FAISS)** e un componente di **RAG** (Retrieval-Augmented Generation) per fornire risposte contestualizzate.

---

## 🚀 Quickstart

Creare una cartella con all'interno i file della cartella codice, nella stessa cartella:

```bash
# crea ambiente virtuale
# Windows
py -3 -m venv .venv && .venv\Scripts\activate
# macOS/Linux
python3 -m venv .venv && source .venv/bin/activate

# installa dipendenze
pip install -U pip
pip install -r requirements.txt

# configura variabili d'ambiente
cp .env
# modifica .env e aggiungi la tua API_KEY

# avvia l'app
streamlit run app_streamlit.py
```

Apri il link mostrato da Streamlit, ad esempio:
👉 [http://localhost:8501](http://localhost:8501)

---

## 🧩 Architettura del progetto

```
.
├─ app_streamlit.py         # Interfaccia Streamlit
├─ v11.py                   # Motore principale (ingest, RAG, retrieval)
├─ requirements.txt         # Dipendenze Python
├─ .env                     # (privato) chiavi API e parametri locali
├─ README.md
│
├─ docs/                    # Documenti sorgente (PDF, DOCX, AKN, ecc.)
│   ├─ agid_linee_guida/
│   ├─ lg-open-data_v1.0.1.pdf
│   └─ ...
│   ├─ ontologies/              # Ontologie / riferimenti semantici (JSON, RDF, ecc.)
│   ├─ Transparency-AP_IT.json
│   ├─ gdpr.pdf
│   └─ ...
│
├─ var/                     # File generati automaticamente (NON versionare)
│   ├─ bm25_index.json
│   ├─ faiss_docstore.db
│   ├─ faiss_document_store.json
│   ├─ processed_files.json
│   └─ ...
│
└─ script/                  # Eventuali script CLI o utility
```

---

## ⚙️ Configurazione

### `.env`
La variabile principale è:

```
API_KEY=la_tua_api_key_qui
```

---

## 💾 Gestione dati e cache

- Tutti gli indici e file generati vengono salvati in `var/`.
  ⚠️ **Non includere questa cartella nel controllo versione** (vedi `.gitignore`).
- I documenti sorgente vanno posizionati in `docs/` e le ontologie in `ontologies/`.
- L'app gestisce l'ingest e l'indicizzazione automatica.

---

## 🧠 Dipendenze principali

- `farm-haystack[faiss]` — document store + retrieval FAISS
- `sentence-transformers` — embedding semantici multilingua
- `PyMuPDF`, `pdfminer.six` — parsing PDF
- `pytesseract`, `pdf2image` — OCR di fallback
- `streamlit` — interfaccia utente

Vedi `requirements.txt` per le versioni complete.

---

## 🧱 Requisiti di sistema

- Python 3.10 / 3.11
- Tesseract OCR (obbligatorio per OCR fallback)
- Poppler (opzionale, per `pdf2image`)
- 1–2 GB RAM consigliati per dataset piccoli/medi

---

## 🧰 Troubleshooting

- **`ModuleNotFoundError: fitz`** → assicurati di avere installato `PyMuPDF`
- **Tesseract non trovato** → aggiungi al PATH di sistema (es. `C:\Program Files\Tesseract-OCR`)
- **Errore FAISS** → controlla che l’ambiente abbia i permessi di scrittura in `var/`
- **Modelli non scaricati** → verifica connessione Internet alla prima esecuzione
