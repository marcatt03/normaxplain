#!/usr/bin/env python3
"""
NormaXplain CLI - Entry point unificato
Usage:
    python cli.py ingest [--reindex]
    python cli.py ask "domanda" [--top_k 10] [--no-enrich]
    python cli.py test-retrieval "query" [--top_k 20]
"""

import argparse
import sys
from pathlib import Path

import script as nx
from script.config import (
    DOCS_DIR, _faiss_bin_candidates, _faiss_cfg_candidates,
    SQLITE_PATH, PROCESSED_FILES_JSON
)


def cmd_ingest(args):
    """Comando: ingest - Indicizza documenti"""
    if args.reindex:
        print("🔄 Reindex richiesto: rimuovo indici e file processed...")
        for p in _faiss_bin_candidates() + _faiss_cfg_candidates() + [SQLITE_PATH, PROCESSED_FILES_JSON]:
            try:
                p.unlink(missing_ok=True)
            except Exception:
                pass
        print("✅ Pulizia completata.")

    print(f"📚 Inizio indicizzazione da {DOCS_DIR}...")
    nx.load_transparency_jsonld()
    ds, retriever = nx.ingest_documents(DOCS_DIR)
    print("✅ Indicizzazione completata!")


def cmd_ask(args):
    """Comando: ask - Fai domande (singola o REPL)"""
    # Carica indice
    try:
        nx.load_transparency_jsonld()
        ds, retriever = nx.load_document_store_for_ask()
    except SystemExit as e:
        print(f"❌ {e}")
        sys.exit(2)

    enable_enrichment = not args.no_enrich

    if args.question:
        # Domanda singola
        answer = nx.ask(
            args.question,
            retriever,
            document_store=ds,
            top_k=args.top_k,
            enable_enrichment=enable_enrichment
        )
        print("\n📝 RISPOSTA:\n")
        print(answer)
    else:
        # REPL interattivo
        print("\n💬 Modalità interattiva. Digita 'exit' per uscire.\n")
        while True:
            try:
                q = input("Domanda: ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if q.lower() in {"exit", "quit"}:
                break
            if not q:
                continue
            answer = nx.ask(
                q,
                retriever,
                document_store=ds,
                top_k=args.top_k,
                enable_enrichment=enable_enrichment
            )
            print("\n📝 RISPOSTA:\n")
            print(answer)
            print()


def cmd_test_retrieval(args):
    """Comando: test-retrieval - Testa solo il retrieval"""
    try:
        nx.load_transparency_jsonld()
        ds, retriever = nx.load_document_store_for_ask()
    except SystemExit as e:
        print(f"❌ {e}")
        sys.exit(2)

    print(f"🔍 Test retrieval per: '{args.query}' (top_k={args.top_k})")
    docs = nx.hybrid_retrieve(args.query, retriever, top_k=args.top_k)

    print(f"\n✅ Trovati {len(docs)} documenti:\n")
    for i, doc in enumerate(docs, 1):
        meta = doc.meta or {}
        print(f"[{i}] {Path(meta.get('source', '?')).name} (chunk {meta.get('chunk_id', 0)})")
        print(f"    Preview: {doc.content[:200]}...")
        print()


def main():
    parser = argparse.ArgumentParser(
        description="NormaXplain CLI - Sistema RAG per trasparenza PA",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Subcommand: ingest
    p_ingest = subparsers.add_parser("ingest", help="Indicizza documenti da ./docs")
    p_ingest.add_argument("--reindex", action="store_true", help="Cancella indice e reindicizza tutto")
    p_ingest.set_defaults(func=cmd_ingest)

    # Subcommand: ask
    p_ask = subparsers.add_parser("ask", help="Fai una domanda (singola o REPL)")
    p_ask.add_argument("question", nargs="?", help="Domanda (opzionale per REPL)")
    p_ask.add_argument("--top_k", type=int, default=10, help="Numero chunk da recuperare")
    p_ask.add_argument("--no-enrich", action="store_true", help="Disabilita enrichment risposta")
    p_ask.set_defaults(func=cmd_ask)

    # Subcommand: test-retrieval
    p_test = subparsers.add_parser("test-retrieval", help="Testa solo retrieval")
    p_test.add_argument("query", help="Query di test")
    p_test.add_argument("--top_k", type=int, default=20, help="Numero risultati")
    p_test.set_defaults(func=cmd_test_retrieval)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
