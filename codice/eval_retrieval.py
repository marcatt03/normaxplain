#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import csv, time, argparse, math
from statistics import mean
import sys, pathlib


import script as nx

def parse_gold(cell):
    # split by "|||", pulizia e lowercase
    return [p.strip().lower() for p in (cell or "").split("|||") if p.strip()]

def flatten_meta(doc):
    """
    Ritorna una stringa lowercase con TUTTI i valori utili dei metadati,
    così possiamo fare substring matching robusto su tutto il meta.
    """
    meta = getattr(doc, "meta", {}) or {}
    pieces = []
    # campi comuni utili se presenti
    for k in ("source", "riferimento_normativo", "titolo", "title", "path", "file", "source_type"):
        v = meta.get(k)
        if v:
            pieces.append(str(v))
    # aggiungi tutti gli altri valori del meta
    for k, v in meta.items():
        if v and k not in ("source", "riferimento_normativo", "titolo", "title", "path", "file", "source_type"):
            pieces.append(str(v))
    # aggiungi anche l'id del documento se esiste
    if getattr(doc, "id", None):
        pieces.append(str(doc.id))
    return " ## ".join(pieces).lower()

def match_hit(doc, gold_patterns):
    flat = flatten_meta(doc)
    # match se QUALSIASI pattern è substring della stringa flatten dei metadati
    return any(p in flat for p in gold_patterns)


def recall_at_k(docs, gold, k):
    """Binary recall@k: 1 if at least one relevant document appears in the top-k, else 0."""
    return 1.0 if any(match_hit(d, gold) for d in docs[:k]) else 0.0

# --- New metric helpers ---
def precision_at_k(docs, gold, k):
    """Precision@k: fraction of top-k that are relevant."""
    if k <= 0:
        return 0.0
    hits = sum(1.0 for d in docs[:k] if match_hit(d, gold))
    return hits / float(k)

def mrr_at_k(docs, gold, k):
    """Mean Reciprocal Rank at k for a single query (returns RR, not mean across queries)."""
    for i, d in enumerate(docs[:k], start=1):
        if match_hit(d, gold):
            return 1.0 / i
    return 0.0

def relevance_list(docs, gold, k):
    """Return list of binary relevances for docs[:k]."""
    return [1.0 if match_hit(d, gold) else 0.0 for d in docs[:k]]

def dcg_from_rels(rels):
    """Compute DCG given a list of gains (binary here), position starting at 1."""
    import math as _math
    dcg = 0.0
    for i, g in enumerate(rels, start=1):
        if g > 0:
            dcg += g / _math.log2(i + 1)
    return dcg

def idcg_from_rels(rels):
    """Ideal DCG for the given number of relevant items in the evaluated list."""
    import math as _math
    R = int(sum(1 for g in rels if g > 0))
    if R == 0:
        return 0.0
    # Best case: all R relevant items are ranked first
    return sum(1.0 / _math.log2(i + 1) for i in range(1, R + 1))

def ndcg_at_k(docs, gold, k):
    rels = relevance_list(docs, gold, k)
    dcg = dcg_from_rels(rels)
    idcg = idcg_from_rels(rels)
    return (dcg / idcg) if idcg > 0 else 0.0

# --- Helper to extract concise label for a document (for CSV dump) ---
def doc_label(doc):
    meta = getattr(doc, "meta", {}) or {}
    src = meta.get("source") or ""
    rif = meta.get("riferimento_normativo") or ""
    st  = meta.get("source_type") or ""
    return (str(src) + " | " + str(rif) + " | " + str(st)).strip()

def run_pipeline(q, retriever, top_k=10, ablate=None):
    """
    Riproduce fedelmente la parte retrieval di ask, con ablation opzionale.
    """
    q_retr = nx.expand_query(q)
    dense_docs = retriever.retrieve(q_retr, top_k=top_k*3) or []
    dense_pairs = [(d, float(d.score or 0.0)) for d in dense_docs]
    bm25_pairs = nx.bm25_search(q_retr, top_k=top_k*3)
    fuzzy_pairs = nx.fuzzy_fallback(q_retr, top_k=top_k*2) if not bm25_pairs else []

    def _rank_map(pairs):
        return {id(d): i+1 for i,(d,_) in enumerate(sorted(pairs, key=lambda x: x[1], reverse=True))}
    K_RRF = 60

    # ablation switches
    use_rrf   = not (ablate and ablate.get("no_rrf"))
    use_dense = not (ablate and ablate.get("bm25_only"))
    use_bm25  = not (ablate and ablate.get("dense_only"))
    use_rerank= not (ablate and ablate.get("no_rerank"))
    use_mmr   = not (ablate and ablate.get("no_mmr"))
    use_merge = not (ablate and ablate.get("no_merge"))
    use_pair  = not (ablate and ablate.get("no_pairing"))

    # RRF or single-channel
    if use_rrf:
        r_dense = _rank_map(dense_pairs) if use_dense else {}
        r_bm25  = _rank_map(bm25_pairs)  if use_bm25  else {}
        r_fuzzy = _rank_map(fuzzy_pairs)
        combined = {}
        doc_by_id = {}
        for d,_ in dense_pairs+bm25_pairs+fuzzy_pairs:
            rid = id(d); s=0.0
            if rid in r_dense: s += 1.0/(K_RRF+r_dense[rid])
            if rid in r_bm25:  s += 1.0/(K_RRF+r_bm25[rid])
            if rid in r_fuzzy: s += 1.0/(K_RRF+r_fuzzy[rid])
            # meta_boost
            s += nx.meta_boost(q, d)
            combined[(d.meta.get("source",""), int(d.meta.get("chunk_id",0)))] = s
            doc_by_id[(d.meta.get("source",""), int(d.meta.get("chunk_id",0)))] = d
        ranked = [doc_by_id[k] for k,_ in sorted(combined.items(), key=lambda x:x[1], reverse=True)]
    else:
        channel = dense_pairs if (use_dense and not use_bm25) else (bm25_pairs if use_bm25 else dense_pairs)
        ranked = [d for d,_ in sorted(channel, key=lambda x:x[1], reverse=True)]

    # merge adiacenti / mmr
    sel = ranked[:top_k*2]
    if use_merge:
        sel = nx.merge_adjacent_chunks(sel)
    if use_mmr:
        sel = nx.mmr_diversify(sel, k=top_k*2)

    # rerank
    if use_rerank:
        sel = nx.rerank_passages(q, sel, top_k=top_k)

    # pairing opzionale
    if use_pair and any(t in q.lower() for t in ["formato","licenza","frequenza","open data","riuso","dcat"]):
        # semplice: imponi almeno 1 AKN + 1 AgID se presenti
        has_norma = any((d.meta or {}).get("source_type")=="norma_akn" for d in sel)
        has_agid  = any((d.meta or {}).get("source_type")=="agid_linee_guida" for d in sel)
        if not (has_norma and has_agid):
            # fallback: richiama BM25 per la controparte
            need = "agid_linee_guida" if has_norma else "norma_akn"
            cand = [d for d,_ in bm25_pairs if (d.meta or {}).get("source_type")==need]
            for d in cand:
                if d not in sel:
                    sel.append(d)
                if any((e.meta or {}).get("source_type")!=need for e in sel):
                    break

    return sel[:top_k]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold_csv", required=True)
    ap.add_argument("--k", type=int, default=None, help="(DEPRECATED) Use --ks instead")
    ap.add_argument("--ks", type=str, default="10", help="Comma-separated list of k values, e.g., 3,5,10")
    ap.add_argument("--mode", default="full", choices=["full","bm25_only","dense_only","no_rrf","no_rerank","no_mmr","no_merge","no_pairing"])
    ap.add_argument("--debug", action="store_true", help="Stampa metadati dei top-3 per calibrare i pattern gold")
    ap.add_argument("--out_csv", type=str, default=None, help="Se fornito, salva risultati per-query in CSV")
    ap.add_argument("--dump_top", type=int, default=0, help="Se >0, include etichette dei primi N documenti nei risultati")
    args = ap.parse_args()

    # carica indice e retriever come fa ask
    store, retriever = nx.load_document_store_for_ask()

    # parse ks
    try:
        ks_list = sorted({int(x.strip()) for x in (args.ks or "10").split(",") if x.strip()})
    except Exception:
        ks_list = [10]

    cfg = {args.mode: True} if args.mode != "full" else {}
    rows = []
    with open(args.gold_csv, newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        for r in rd:
            q = r["question"]; gold = parse_gold(r["gold_sources"])
            t0 = time.time()
            docs = run_pipeline(q, retriever, top_k=max(ks_list), ablate=cfg)
            latency_ms = int((time.time()-t0)*1000)

            if args.debug:
                print("\n[DEBUG] Q:", q)
                for i, d in enumerate(docs[:3], 1):
                    meta = (getattr(d, "meta", {}) or {})
                    print(f"  TOP{i} meta.keys= {list(meta.keys())}")
                    print(f"  TOP{i} source= {meta.get('source')}")
                    print(f"  TOP{i} rif=    {meta.get('riferimento_normativo')}")
                    print(f"  TOP{i} type=   {meta.get('source_type')}")
                    flat = flatten_meta(d)
                    print(f"  TOP{i} FLAT=   {flat[:200]}{'...' if len(flat)>200 else ''}")

            # compute metrics for each k
            per_k = {}
            for k in ks_list:
                per_k[k] = {
                    "recall": recall_at_k(docs, gold, k),
                    "precision": precision_at_k(docs, gold, k),
                    "ndcg": ndcg_at_k(docs, gold, k),
                    "rr": mrr_at_k(docs, gold, k),
                }

            # optional: build dump of top-N labels
            dump = {}
            if args.dump_top and args.dump_top > 0:
                for i, d in enumerate(docs[:args.dump_top], 1):
                    dump[f"top{i}"] = doc_label(d)

            rows.append({
                "id": r.get("id",""),
                "question": q,
                "metrics": per_k,
                "latency_ms": latency_ms,
                "dump": dump
            })

    # aggregate
    agg = {k: {"recall": [], "precision": [], "ndcg": [], "rr": []} for k in ks_list}
    for row in rows:
        for k, vals in row["metrics"].items():
            for m in ("recall","precision","ndcg","rr"):
                agg[k][m].append(vals[m])

    # print summary
    print(f"\nMODE={args.mode}  N={len(rows)}")
    for k in ks_list:
        rmean = mean(agg[k]["recall"]) if agg[k]["recall"] else 0.0
        pmean = mean(agg[k]["precision"]) if agg[k]["precision"] else 0.0
        nmean = mean(agg[k]["ndcg"]) if agg[k]["ndcg"] else 0.0
        rrmean= mean(agg[k]["rr"]) if agg[k]["rr"] else 0.0
        lat_median = sorted(r["latency_ms"] for r in rows)[len(rows)//2] if rows else 0
        print(f"k={k} | Recall: {rmean:.3f} | Precision: {pmean:.3f} | nDCG: {nmean:.3f} | MRR: {rrmean:.3f} | Latenza mediana: {lat_median} ms")

    # optional CSV dump
    if args.out_csv:
        fieldnames = ["id","question","latency_ms"]
        # add metric columns per k
        for k in ks_list:
            fieldnames += [f"recall@{k}", f"precision@{k}", f"ndcg@{k}", f"rr@{k}"]
        # add dump_top columns
        if args.dump_top and args.dump_top > 0:
            fieldnames += [f"top{i}" for i in range(1, args.dump_top+1)]
        with open(args.out_csv, "w", newline="", encoding="utf-8") as fo:
            wr = csv.DictWriter(fo, fieldnames=fieldnames)
            wr.writeheader()
            for row in rows:
                out = {"id": row["id"], "question": row["question"], "latency_ms": row["latency_ms"]}
                for k, vals in row["metrics"].items():
                    out[f"recall@{k}"] = f"{vals['recall']:.3f}"
                    out[f"precision@{k}"] = f"{vals['precision']:.3f}"
                    out[f"ndcg@{k}"] = f"{vals['ndcg']:.3f}"
                    out[f"rr@{k}"] = f"{vals['rr']:.3f}"
                if args.dump_top and args.dump_top > 0:
                    for i in range(1, args.dump_top+1):
                        out[f"top{i}"] = row["dump"].get(f"top{i}", "")
                wr.writerow(out)
        print(f"\n[OK] Risultati per-query salvati in: {args.out_csv}")

if __name__ == "__main__":
    main()