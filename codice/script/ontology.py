"""
Gestione ontologia Transparency-AP_IT e metadati AgID
"""
import json
import re
from typing import Dict

from .config import TRANSPARENCY_JSONLD_CANDIDATES

# Global ontology map
TRAPIT_MAP: Dict[str, str] = {}

# Fallback mappings se il JSON-LD non è disponibile
_TRAPIT_FALLBACK = {
    "obbligo di pubblicazione": "https://w3id.org/italia/onto/Transparency/TransparencyObligation",
    "risorsa": "https://w3id.org/italia/onto/Transparency/TransparencyResource",
    "attivita di pubblicazione": "https://w3id.org/italia/onto/Transparency/TransparencyPublicationActivity",
    "soggetto": "https://w3id.org/italia/onto/Transparency/TransparencySubject",
}

# AgID format patterns
AGID_FORMAT_PATTERNS = [
    (re.compile(r"\b(?:open\s*data|formato\s*aperto|machine[- ]?readable)\b", re.I), "CSV/JSON"),
    (re.compile(r"\bcsv\b", re.I), "CSV"),
    (re.compile(r"\bjson(?:-ld)?\b", re.I), "JSON"),
    (re.compile(r"\brdf\b|\b(dcat\s*-?ap\s*-?it|turtle|trig|n-?triples)\b", re.I), "RDF/DCAT-AP IT"),
    (re.compile(r"\bxml\b", re.I), "XML"),
    (re.compile(r"pdf\s*/?a?|pdf-?a", re.I), "PDF/PDF-A"),
]

# AgID license patterns
AGID_LICENSE_PATTERNS = [
    (re.compile(r"\biodl\s*(?:2\.0)?\b", re.I), "IODL"),
    (re.compile(r"\bcc\s*-?by(?:-?4(?:\.0)?)?\b|creative\s*commons\s*by\b", re.I), "CC-BY"),
    (re.compile(r"\bcc0\b|public\s*domain\b", re.I), "CC0"),
    (re.compile(r"\blicenza\s+apert[ae]\b|rius[o|i]\b|riutilizz[oa]\b", re.I), "Licenza aperta"),
]

# DCAT-AP_IT canonicalization
DCAT_FORMAT_CANON = {
    "text/csv": "CSV",
    "csv": "CSV",
    "application/json": "JSON",
    "json": "JSON",
    "application/xml": "XML",
    "xml": "XML",
    "pdf/a": "PDF/PDF-A",
    "pdf-a": "PDF/PDF-A",
    "pdf": "PDF/PDF-A",
}

DCAT_LICENSE_CANON = {
    "iodl 2.0": "IODL",
    "iodl": "IODL",
    "cc-by-4.0": "CC-BY",
    "cc by 4.0": "CC-BY",
    "cc-by": "CC-BY",
    "cc0": "CC0",
}


def load_transparency_jsonld():
    """
    Carica Transparency-AP_IT.jsonld e popola TRAPIT_MAP con label → IRI.
    Supporta skos:prefLabel, rdfs:label, dct:title e fallback su frammento @id.
    """
    global TRAPIT_MAP
    TRAPIT_MAP = {}
    wanted_langs = {"it", "en"}  # preferenze lingue

    def _labels_from(node):
        """Estrae label da un nodo JSON-LD"""
        lbls = []
        for key in ("skos:prefLabel", "rdfs:label", "dct:title", "label", "name"):
            v = node.get(key)
            if not v:
                continue
            if isinstance(v, list):
                for x in v:
                    if isinstance(x, dict):
                        lang = (x.get("@language") or x.get("@lang") or "").lower()
                        if (not lang) or (lang in wanted_langs):
                            lbls.append(x.get("@value", "").strip())
                    else:
                        lbls.append(str(x).strip())
            elif isinstance(v, dict):
                lang = (v.get("@language") or v.get("@lang") or "").lower()
                if (not lang) or (lang in wanted_langs):
                    lbls.append(v.get("@value", "").strip())
            else:
                lbls.append(str(v).strip())

        # Pulisci e normalizza
        out = []
        for s in lbls:
            s = re.sub(r"\s+", " ", s or "").strip()
            if s:
                out.append(s)
        return out

    for cand in TRANSPARENCY_JSONLD_CANDIDATES:
        try:
            if not cand.exists():
                continue
            txt = cand.read_text(encoding="utf-8")
            data = json.loads(txt)
            graph = data.get("@graph") or []
            if not isinstance(graph, list):
                graph = []

            count = 0
            for node in graph:
                iri = node.get("@id")
                if not iri or not isinstance(iri, str):
                    continue

                labels = _labels_from(node)

                # Fallback: se non ci sono label, prova dal frammento IRI
                if not labels:
                    frag = iri.rsplit("/", 1)[-1].replace("_", " ").replace("-", " ").strip()
                    if frag and "Transparency" in iri:
                        labels = [frag]

                for lab in labels:
                    key = re.sub(r"\s+", " ", lab.lower())
                    if key and iri:
                        TRAPIT_MAP[key] = iri
                        count += 1

            print(f"✅ Ontologia Transparency caricata da {cand.name}: {count} label→IRI")
            return

        except Exception as e:
            print(f"⚠️ Transparency JSON-LD parse fallita ({cand}): {e}")

    print("⚠️ Attenzione: nessun file JSON-LD Transparency trovato (si useranno i fallback).")


def trapit_lookup(label: str) -> str:
    """
    Cerca IRI Transparency da label italiana/inglese.
    Usa TRAPIT_MAP se disponibile, altrimenti fallback.
    """
    lab = re.sub(r"\s+", " ", (label or "").strip().lower())
    if not lab:
        return ""

    # Lookup diretto
    if lab in TRAPIT_MAP:
        return TRAPIT_MAP[lab]

    # Fallback con normalizzazione per termini comuni
    if lab.startswith("pubblicaz"):
        return TRAPIT_MAP.get("publication activity", _TRAPIT_FALLBACK.get("attivita di pubblicazione", ""))
    if "obblig" in lab:
        return TRAPIT_MAP.get("transparency obligation", _TRAPIT_FALLBACK.get("obbligo di pubblicazione", ""))
    if "sogget" in lab:
        return TRAPIT_MAP.get("transparency subject", _TRAPIT_FALLBACK.get("soggetto", ""))
    if "risors" in lab or "file" in lab or "document" in lab:
        return TRAPIT_MAP.get("transparency resource", _TRAPIT_FALLBACK.get("risorsa", ""))

    return ""


def attach_trapit_iris(meta: dict) -> None:
    """
    Aggiunge IRI Transparency-AP_IT a metadati esistenti.
    Modifica il dict in-place.
    """
    if not isinstance(meta, dict):
        return

    # Obligation
    if meta.get("obbligo") and not meta.get("trapit_obligation_iri"):
        meta["trapit_obligation_iri"] = trapit_lookup("obbligo di pubblicazione")

    # Subject
    if meta.get("soggetto_obbligato") and not meta.get("trapit_subject_iri"):
        meta["trapit_subject_iri"] = trapit_lookup("soggetto")

    # Resource
    if meta.get("formato") and not meta.get("trapit_resource_iri"):
        meta["trapit_resource_iri"] = trapit_lookup("risorsa")

    # Activity
    hint = meta.get("obbligo", "") + meta.get("sezione_amministrazione_trasparente", "")
    if "pubblic" in hint.lower() and not meta.get("trapit_activity_iri"):
        meta["trapit_activity_iri"] = trapit_lookup("attivita di pubblicazione")


def infer_agid_hints(text: str) -> dict:
    """
    Estrae hint formato/licenza da testo linee guida AgID.
    Usa pattern euristici per riconoscere indicazioni implicite.
    """
    out = {}
    low = (text or "").lower()

    # Formato
    for rx, fmt in AGID_FORMAT_PATTERNS:
        if rx.search(low):
            out.setdefault("formato", fmt)
            break

    # Preferenza per formati aperti se indicazione generica
    if out.get("formato") in {"Licenza aperta", "RDF/DCAT-AP IT", "PDF/PDF-A"} or not out.get("formato"):
        if re.search(r"formato\s*aperto|open\s*data|machine[- ]?readable", low):
            out["formato"] = out.get("formato") or "CSV/JSON"

    # Licenza
    for rx, lic in AGID_LICENSE_PATTERNS:
        if rx.search(low):
            out.setdefault("licenza", lic)
            break

    return out


def canon_fmt(x: str) -> str:
    """Canonicalizza formato secondo DCAT-AP_IT"""
    k = (x or "").lower().strip()
    for key, val in DCAT_FORMAT_CANON.items():
        if key in k:
            return val
    return x


def canon_lic(x: str) -> str:
    """Canonicalizza licenza secondo DCAT-AP_IT"""
    k = (x or "").lower().strip()
    for key, val in DCAT_LICENSE_CANON.items():
        if key in k:
            return val
    return x
