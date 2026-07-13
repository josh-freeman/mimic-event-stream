"""Offline OMOP code -> human-readable name resolution for EHRSHOT codes.

EHRSHOT's flat table uses OMOP standard codes ("SNOMED/59621000",
"LOINC/29742-4"); the local data ships no OMOP CONCEPT dictionary, so the names
below were resolved once from public terminology services (SNOMED CT
international browser; NLM LOINC) and frozen here for deterministic, offline use.
`CODE_NAMES` is populated by `scripts`-style one-off resolution
(`resolve_codes_live`), then committed. Unknown codes return the raw code.
"""
from __future__ import annotations

# Frozen public concept names (code -> short name). Resolved once from public
# terminology services (SNOMED via CSIRO Ontoserver FHIR $lookup + findacode;
# LOINC via NLM Clinical Tables) and committed for offline determinism. Extend by
# running resolve_codes_live()/Ontoserver on new top codes.
CODE_NAMES: dict[str, str] = {
    "LOINC/29742-4": "Date last dose",
    "SNOMED/59621000": "Essential hypertension",
    "SNOMED/55822004": "Hyperlipidemia",
    "SNOMED/313436004": "Type 2 diabetes mellitus without complication",
    "SNOMED/49436004": "Atrial fibrillation",
    "SNOMED/82423001": "Chronic pain",
    "SNOMED/46177005": "End-stage renal disease",
    "SNOMED/93796005": "Primary malignant neoplasm of female breast",
    "SNOMED/737295003": "Transplanted kidney present",
    "SNOMED/737296002": "Transplanted lung present",
    # disease codes resolved for the survival analysis (SNOMED via Ontoserver)
    "SNOMED/42343007": "Congestive heart failure",
    "SNOMED/60046008": "Pleural effusion",
    "SNOMED/102594003": "Abnormal ECG",
    "SNOMED/14669001": "Acute renal failure syndrome",
    "SNOMED/267530009": "Acute posthaemorrhagic anaemia",
    "SNOMED/68566005": "Urinary tract infection",
    "SNOMED/44054006": "Type 2 diabetes",
    "SNOMED/267447008": "Hyponatraemia",
    "SNOMED/78275009": "Obstructive sleep apnoea",
    "SNOMED/46621007": "Atelectasis",
    "SNOMED/367391008": "Malaise",
}


def resolve(code: str) -> str:
    """Human-readable name for an OMOP 'VOCAB/concept' code, or the code itself."""
    return CODE_NAMES.get(code, code)


def resolve_codes_live(codes: list[str], timeout: float = 8.0) -> dict[str, str]:
    """Look up SNOMED / LOINC concept names from public, no-auth services.

    Used once to populate CODE_NAMES (network required). SNOMED via the
    international browser snowstorm API; LOINC via the NLM Clinical Table Search
    Service. These are public concept identifiers (not patient data).
    """
    import json
    import urllib.parse
    import urllib.request

    out: dict[str, str] = {}
    for code in codes:
        if "/" not in code:
            continue
        vocab, concept = code.split("/", 1)
        name = None
        try:
            if vocab == "SNOMED":
                url = (
                    "https://browser.ihtsdotools.org/snowstorm/snomed-ct/"
                    f"browser/MAIN/concepts/{urllib.parse.quote(concept)}"
                )
                with urllib.request.urlopen(url, timeout=timeout) as r:
                    d = json.load(r)
                name = (d.get("pt") or d.get("fsn") or {}).get("term")
            elif vocab in ("LOINC",):
                url = (
                    "https://clinicaltables.nlm.nih.gov/api/loinc_items/v3/search"
                    f"?terms={urllib.parse.quote(concept)}&df=LOINC_NUM,LONG_COMMON_NAME"
                )
                with urllib.request.urlopen(url, timeout=timeout) as r:
                    d = json.load(r)
                rows = d[3] if len(d) > 3 else []
                name = rows[0][1] if rows else None
        except Exception:  # noqa: BLE001 - best-effort enrichment, never fatal
            name = None
        if name:
            out[code] = name
    return out
