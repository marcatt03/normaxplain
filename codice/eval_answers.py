#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Valutazione end-to-end delle risposte generate da nx.ask:
- Score 0..4 basato sulla copertura delle sezioni chiave (cosa pubblicare, formato, quando, licenza)
- Conteggio e presenza di citazioni [n]
- Heuristiche aggiuntive (presenza riferimenti normativi "art.", "d.lgs", "agid")
- Latenza e lunghezza risposta
- Opzionali: dump per-query su CSV e salvataggio risposte su JSONL per audit
"""

import csv, argparse, time, re, json, statistics, sys, pathlib, importlib.util

# --- import 
import script as nx
from script.config import (
    DOCS_DIR,
    PROCESSED_FILES_JSON,
    EMBEDDING_MODEL,
    RERANKER_MODEL,
    VAR_DIR,
    _faiss_bin_candidates,
    _faiss_cfg_candidates,
    SQLITE_PATH,
    PROCESSED_FILES_JSON as PROC_FILE,
)


# -----------------------
#   Heuristic checkers
# -----------------------

SECTION_KEYS = {
    "cosa":    [r"\bcosa\s+pubblicare\b", r"\boggetto\b", r"\bcontenuti\s+minimi\b", r"\bche\s+cosa\b"],
    "formato": [r"\bformato\b", r"\baperto\b", r"\bopen\s*data\b", r"\bdcat\b"],
    "quando":  [r"\bquando\b", r"\bfrequenza\b", r"\baggiornamento\b", r"\bentro\b"],
    "licenza": [r"\blicenza\b", r"\briuso\b", r"\bcc-?by\b", r"\biodl\b", r"\bitalian\s+open\s+data\s+license\b"],
}

NORM_REF_KEYS = [r"\bart\.\s*\d+", r"\bd\.lgs\b", r"\bagid\b", r"\banac\b", r"\blinee\s+guida\b"]


def _regex_any(text: str, patterns):
    t = text.lower()
    return any(re.search(p, t) for p in patterns)


def has_section(text: str, section: str) -> bool:
    pats = SECTION_KEYS.get(section, [])
    return _regex_any(text, pats)


def extract_citations(ans: str):
    """
    Estrae citazioni numeriche stile [1], [2], ...
    Ritorna: (set_di_indici, conteggio)
    """
    inds = set(int(m.group(1)) for m in re.finditer(r"\[(\d+)\]", ans))
    return inds, len(inds)


def has_norm_reference(text: str) -> bool:
    return _regex_any(text, NORM_REF_KEYS)


def score_answer(ans: str, focus: str = None):
    """
    Restituisce un dizionario con:
      - flags per sezione
      - score 0..4
      - cites_count, has_norm_ref
    """
    flags = {
        "cosa": has_section(ans, "cosa"),
        "formato": has_section(ans, "formato"),
        "quando": has_section(ans, "quando"),
        "licenza": has_section(ans, "licenza"),
    }
    score = sum(1 for v in flags.values() if v)

    if focus:
        # se l'utente specifica un focus, penalizza se assente
        if not has_section(ans, focus):
            score = max(0, score - 1)

    cites_set, cites_count = extract_citations(ans)
    flags["has_citation"] = cites_count > 0
    flags["cites_count"] = cites_count
    flags["has_norm_ref"] = has_norm_reference(ans)

    return {
        "score": score,
        "flags": flags
    }


def main():
    ap = argparse.ArgumentParser(description="Valuta risposte end-to-end da v11.ask")
    ap.add_argument("--gold_csv", required=True, help="CSV con colonne: id,question[,focus]")
    ap.add_argument("--top_k", type=int, default=8, help="top-k passaggi per v11.ask (default: 8)")
    ap.add_argument("--out_csv", type=str, default=None, help="Se valorizzato, salva risultati per-query su CSV")
    ap.add_argument("--save_jsonl", type=str, default=None, help="Se valorizzato, salva (id, domanda, risposta, metriche) su JSONL")
    ap.add_argument("--debug", action="store_true", help="Stampa anteprima risposta per 2-3 righe e flag rilevati")
    args = ap.parse_args()

    # carica indice e retriever come fa v11.ask
    store, retriever = nx.load_document_store_for_ask()

    # leggi domande
    rows = []
    with open(args.gold_csv, newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        for r in rd:
            rows.append(r)

    # prepara output opzionali
    csv_writer = None
    fo_csv = None
    if args.out_csv:
        fo_csv = open(args.out_csv, "w", newline="", encoding="utf-8")
        fieldnames = [
            "id", "question", "focus",
            "score", "has_citation", "cites_count", "has_norm_ref",
            "has_cosa", "has_formato", "has_quando", "has_licenza",
            "latency_ms", "answer_len"
        ]
        csv_writer = csv.DictWriter(fo_csv, fieldnames=fieldnames)
        csv_writer.writeheader()

    fo_jsonl = None
    if args.save_jsonl:
        fo_jsonl = open(args.save_jsonl, "w", encoding="utf-8")

    per_scores = []
    per_has_cit = []
    per_norm_ref = []
    per_latency = []
    per_answer_len = []

    for r in rows:
        q = r["question"]
        focus = r.get("focus") or None

        t0 = time.time()
        ans = nx.ask(q, retriever, store, top_k=args.top_k)
        ms = int((time.time() - t0) * 1000)

        metrics = score_answer(ans, focus=focus)
        score = metrics["score"]
        flags = metrics["flags"]

        per_scores.append(score)
        per_has_cit.append(1 if flags["has_citation"] else 0)
        per_norm_ref.append(1 if flags["has_norm_ref"] else 0)
        per_latency.append(ms)
        per_answer_len.append(len(ans))

        if args.debug:
            preview = ans.strip().splitlines()
            preview = "\n".join(preview[:3]) + ("..." if len(preview) > 3 else "")
            print(f"\n[DEBUG] Q: {q}")
            print(f"[DEBUG] Preview risposta:\n{preview}")
            print(f"[DEBUG] Score={score}  Flags={flags}  Latenza={ms} ms")

        if csv_writer:
            csv_writer.writerow({
                "id": r.get("id", ""),
                "question": q,
                "focus": focus or "",
                "score": score,
                "has_citation": int(flags["has_citation"]),
                "cites_count": int(flags["cites_count"]),
                "has_norm_ref": int(flags["has_norm_ref"]),
                "has_cosa": int(flags["cosa"]),
                "has_formato": int(flags["formato"]),
                "has_quando": int(flags["quando"]),
                "has_licenza": int(flags["licenza"]),
                "latency_ms": ms,
                "answer_len": len(ans)
            })

        if fo_jsonl:
            fo_jsonl.write(json.dumps({
                "id": r.get("id", ""),
                "question": q,
                "focus": focus,
                "answer": ans,
                "metrics": metrics,
                "latency_ms": ms
            }, ensure_ascii=False) + "\n")

    # chiudi eventuali file
    if fo_csv:
        fo_csv.close()
    if fo_jsonl:
        fo_jsonl.close()

    # riepilogo
    N = len(rows)
    avg_score = sum(per_scores) / N if N else 0.0
    pct_cit = 100.0 * sum(per_has_cit) / N if N else 0.0
    pct_norm = 100.0 * sum(per_norm_ref) / N if N else 0.0
    med_lat = int(statistics.median(per_latency)) if per_latency else 0
    avg_len = int(sum(per_answer_len) / N) if N else 0

    print(f"N={N}  score medio (0..4)={avg_score:.2f}")
    print(f"% risposte con citazioni: {pct_cit:.1f}%   (% con riferimento normativo esplicito: {pct_norm:.1f}%)")
    print(f"Latenza mediana: {med_lat} ms   Lunghezza media risposta: {avg_len} caratteri")
    print("Done.")
    

if __name__ == "__main__":
    main()