

import os
import re
import json
from dataclasses import dataclass
from typing import List, Dict, Any, Optional

import pandas as pd
import numpy as np
import faiss
import requests
import nltk
nltk.download('punkt')
nltk.download('stopwords')
from nltk.corpus import stopwords

from sentence_transformers import SentenceTransformer
from keybert import KeyBERT
import pdfplumber
import environ

# ============================================================
# CONFIGURATION
# ============================================================

env = environ.Env()
env.read_env(".env")


CPT_EXCEL_PATH = "/content/ob_cpt_df.xlsx"
ICD_EXCEL_PATH = "/content/ob_icd_df.xlsx"

ICD_CODE_COL = "ICD_code"
ICD_SHORT_DESC_COL = "Full_description"

EMBED_MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"

TOP_K = 5
BATCH = 32

KEYBERT_TOP_N = 5
KEYBERT_NGRAM = (1, 3)

MIN_PHRASE_LENGTH = 3
MIN_WORD_COUNT = 2
MIN_RETR_SCORE = 0.12
MIN_COMBINED_SCORE = 0.22
COMBINED_SCORE_ALPHA = 0.7
COMBINED_SCORE_BETA = 0.3
SUBSTRING_BOOST = 0.25

STOPWORDS = set(stopwords.words("english"))
DIGIT_ONLY_RE = re.compile(r'^[\d\W_]+$')


OPENROUTER_API_KEY = env("OPENROUTER_API_KEY")
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

MODEL_NAME = "allenai/olmo-3-32b-think:free"

SYSTEM_PROMPT = """
You are a clinical information extraction assistant for outpatient OB/GYN notes.

Your job:
- Read ONE full clinical note.
- Extract ONLY the clinically meaningful phrases.
- Return a SINGLE JSON object with EXACTLY these keys:

  - "diagnoses": list of diagnosis / problem phrases
  - "labs": list of lab tests or lab panels
  - "imaging": list of imaging studies
  - "vaccines": list of vaccinations given, ordered, or recommended
  - "procedures": list of procedures (non-lab, non-imaging)
  - "depression_screenings": list of depression screening tools
  - "cpt": string with comma-separated CPT codes, or "" if none
  - "icd": list of ICD-10 codes (e.g., "R30.0"), or [] if none
  - "modifier": string CPT modifier (e.g., "QW") or null if none

... (prompt shortened in script for brevity) ...
"""

USER_PROMPT_TEMPLATE = """
Here is the clinical note:

======== NOTE START ========
{note}
======== NOTE END =========

Extract the information and return JSON with keys:
"diagnoses", "labs", "imaging", "vaccines", "procedures", "depression_screenings".
"""

def clean_text(s):
    if s is None or (isinstance(s, float) and pd.isna(s)):
        return ""
    s = str(s)
    s = s.replace("\n", " ").replace("\r", " ").strip()
    s = " ".join(s.split())
    return s

def is_meaningful_phrase(phrase: str) -> bool:
    if not phrase:
        return False
    p = phrase.strip()
    if len(p) < MIN_PHRASE_LENGTH:
        return False
    p = p.strip(" .,:;()-[]{}\"' ")
    if len(p) < MIN_PHRASE_LENGTH:
        return False
    if DIGIT_ONLY_RE.match(p):
        return False
    words = [w for w in re.split(r'\s+', p) if w]
    if len(words) < MIN_WORD_COUNT:
        return False
    if all(w.lower() in STOPWORDS for w in words):
        return False
    return True

def tokenize_for_overlap(s: str) -> List[str]:
    return [w.lower() for w in re.findall(r"\w+", s) if len(w) > 0]

def lexical_overlap_ratio(phrase: str, candidate_text: str) -> float:
    p_tokens = tokenize_for_overlap(phrase)
    if not p_tokens:
        return 0.0
    c_tokens = set(tokenize_for_overlap(candidate_text))
    if not c_tokens:
        return 0.0
    shared = sum(1 for t in p_tokens if t in c_tokens)
    return shared / len(p_tokens)

def candidate_boost_if_substring(phrase: str, candidate_meta: Dict[str,str]) -> float:
    for v in (candidate_meta.get("Short_Descriptor",""), candidate_meta.get("text","")):
        if phrase.lower() in v.lower():
            return SUBSTRING_BOOST
    return 0.0

def load_reports_from_pdf(pdf_path: str) -> List[str]:
    """
    Reads the assignment PDF (4 reports + output expectations)
    and returns a list of raw clinical-note texts (split by Report N markers).
    """
    with pdfplumber.open(pdf_path) as pdf:
        full_text = "\n".join((page.extract_text() or "") for page in pdf.pages)

    parts = re.split(r"(Report\s+\d+:)", full_text)
    reports: List[str] = []
    for i in range(1, len(parts), 2):
        title = parts[i]
        body = parts[i + 1] if i + 1 < len(parts) else ""
        body = re.split(r"Output\s+Expectation?:", body, flags=re.IGNORECASE)[0]
        report_text = (title + "\n" + body).strip()
        if report_text:
            reports.append(report_text)
    return reports

print("Loading CPT Excel:", CPT_EXCEL_PATH)
cpt_df = pd.read_excel(CPT_EXCEL_PATH)
print("CPT rows loaded:", len(cpt_df))

print("Loading embedding model:", EMBED_MODEL_NAME)
embed_model = SentenceTransformer(EMBED_MODEL_NAME)

print("Initializing KeyBERT with same embedding model...")
kw_model = KeyBERT(model=embed_model)

CPT_documents = []          # list of {text, metadata}
CPT_CODE_KEYWORDS = {}      # code → set of keyword tokens
CPT_CODE_SHORT_DESC = {}    # code → short descriptor text

for idx, row in cpt_df.iterrows():
    code = clean_text(row.get("CPT Code", ""))
    short_desc = clean_text(row.get("Short Descriptor", ""))
    if not code or not short_desc:
        continue

    CPT_CODE_SHORT_DESC[code] = short_desc

    keywords = kw_model.extract_keywords(
        short_desc,
        keyphrase_ngram_range=KEYBERT_NGRAM,
        stop_words='english',
        top_n=KEYBERT_TOP_N
    )
    keyphrases = [kp for kp, sc in keywords if kp]
    if not keyphrases:
        keyphrases = [short_desc]

    doc_text = " ; ".join(keyphrases)

    CPT_documents.append({
        "doc_id": f"{idx}",
        "text": doc_text,
        "metadata": {
            "row_index": int(idx),
            "CPT_Code": code,
            "Short_Descriptor": short_desc
        }
    })

    kw_tokens = set()
    for phrase in keyphrases:
        for t in tokenize_for_overlap(phrase):
            if len(t) >= 3 and t not in STOPWORDS:
                kw_tokens.add(t)
    CPT_CODE_KEYWORDS[code] = kw_tokens

if not CPT_documents:
    raise SystemExit("No CPT documents built — check CPT_EXCEL_PATH and Short Descriptor column.")

print("Built CPT keyword-documents:", len(CPT_documents))

cpt_texts = [d["text"] for d in CPT_documents]
embs = []
for i in range(0, len(cpt_texts), BATCH):
    batch_texts = cpt_texts[i:i+BATCH]
    emb = embed_model.encode(batch_texts, convert_to_numpy=True, show_progress_bar=False)
    embs.append(emb)
CPT_embeddings = np.vstack(embs).astype("float32")
EMBED_DIM = CPT_embeddings.shape[1]
print("CPT embeddings shape:", CPT_embeddings.shape)

CPT_index = faiss.IndexFlatIP(EMBED_DIM)

faiss.normalize_L2(CPT_embeddings)
CPT_index.add(CPT_embeddings)
print("CPT FAISS index size:", CPT_index.ntotal)

print("Loading ICD Excel:", ICD_EXCEL_PATH)
icd_df = pd.read_excel(ICD_EXCEL_PATH)
print("ICD rows loaded:", len(icd_df))

if ICD_CODE_COL not in icd_df.columns or ICD_SHORT_DESC_COL not in icd_df.columns:
    raise SystemExit(
        f"ICD Excel columns not found. Expected '{ICD_CODE_COL}' and '{ICD_SHORT_DESC_COL}'. "
        f"Available columns: {list(icd_df.columns)}"
    )

ICD_CODE_SHORT_DESC: Dict[str, str] = {}

for _, row in icd_df.iterrows():
    code = clean_text(row.get(ICD_CODE_COL, ""))
    desc = clean_text(row.get(ICD_SHORT_DESC_COL, ""))
    if not code:
        continue
    ICD_CODE_SHORT_DESC[code.upper()] = desc

print(f"ICD codes loaded into lookup: {len(ICD_CODE_SHORT_DESC)}")

ICD_CODE_PATTERN = re.compile(
    r'\b([A-TV-Z]\d{2}(?:\.\s*\d{1,3})?)\b',
    re.IGNORECASE
)

def normalize_icd_code(raw: str) -> str:
    s = raw.strip().upper()
    s = re.sub(r'\s+', '', s)          # remove spaces inside
    if '.' in s:
        parts = s.split('.')
        s = parts[0] + '.' + ''.join(parts[1:])
    return s

def parse_icd_codes_from_note(note: str) -> List[str]:
    matches = ICD_CODE_PATTERN.findall(note)
    out = []
    seen = set()
    for m in matches:
        code = normalize_icd_code(m)
        if code not in seen:
            seen.add(code)
            out.append(code)
    return out

def call_openrouter(messages, model: str, temperature: float = 0.0) -> str:
    if not OPENROUTER_API_KEY or OPENROUTER_API_KEY.startswith("sk-or-PASTE"):
        raise ValueError(
            "OPENROUTER_API_KEY is not set properly."
        )

    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://localhost",
        "X-Title": "Clinical NLP Extraction Sandbox",
    }

    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
    }

    resp = requests.post(OPENROUTER_URL, headers=headers, json=payload)
    resp.raise_for_status()
    data = resp.json()
    return data["choices"][0]["message"]["content"]

def extract_structured_from_note(note: str) -> Dict[str, Any]:
    user_prompt = USER_PROMPT_TEMPLATE.format(note=note)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": user_prompt},
    ]

    raw_text = call_openrouter(messages, model=MODEL_NAME, temperature=0.0).strip()

    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError:
        start = raw_text.find("{")
        end = raw_text.rfind("}")
        if start != -1 and end != -1 and end > start:
            data = json.loads(raw_text[start:end+1])
        else:
            raise ValueError(f"Model did not return valid JSON:\n{raw_text}")

    keys = [
        "diagnoses",
        "labs",
        "imaging",
        "vaccines",
        "procedures",
        "depression_screenings",
    ]
    for key in keys:
        if key not in data or data[key] is None:
            data[key] = []
        if not isinstance(data[key], list):
            data[key] = [data[key]]

    return data

def retrieve_cpt_candidates_for_phrase_with_combined(phrase: str, top_k: int = TOP_K) -> List[Dict[str,Any]]:
    q = clean_text(phrase)
    if not q:
        return []
    if len(tokenize_for_overlap(q)) < MIN_WORD_COUNT:
        return []
    q_emb = embed_model.encode([q], convert_to_numpy=True).astype("float32")
    faiss.normalize_L2(q_emb)
    D, I = CPT_index.search(q_emb, top_k)
    results = []
    for score, idx in zip(D[0], I[0]):
        if idx < 0:
            continue
        raw_score = float(score)
        if raw_score < MIN_RETR_SCORE:
            continue
        meta = CPT_documents[int(idx)]
        candidate_text = meta.get("text","") + " " + meta["metadata"].get("Short_Descriptor","")
        candidate_text = candidate_text.strip()
        overlap = lexical_overlap_ratio(q, candidate_text)
        boost = candidate_boost_if_substring(q, {
            "Short_Descriptor": meta["metadata"].get("Short_Descriptor",""),
            "text": candidate_text
        })
        combined = COMBINED_SCORE_ALPHA * raw_score + COMBINED_SCORE_BETA * overlap + boost
        if combined < MIN_COMBINED_SCORE:
            continue
        results.append({
            "raw_score": raw_score,
            "overlap": float(overlap),
            "combined_score": float(combined),
            "CPT_Code": meta["metadata"].get("CPT_Code",""),
            "Short_Descriptor": meta["metadata"].get("Short_Descriptor",""),
            "text_excerpt": meta.get("text","")[:1200]
        })
    results.sort(key=lambda x: -x["combined_score"])
    return results

def extract_and_rank_top_weighted_cpt_from_structured(
    note_text: str,
    structured: Dict[str, Any],
    top_k_per_phrase: int = TOP_K,
    max_global: int = 20
) -> List[Dict[str,Any]]:
    note_clean = clean_text(note_text)

    query_phrases: List[str] = []
    for key in ["diagnoses", "labs", "imaging", "vaccines", "procedures", "depression_screenings"]:
        for phrase in structured.get(key, []):
            phrase = clean_text(phrase)
            if is_meaningful_phrase(phrase):
                query_phrases.append(phrase)

    if is_meaningful_phrase(note_clean):
        query_phrases.append(note_clean)

    agg: Dict[str, Dict[str, Any]] = {}
    for q in query_phrases:
        candidates = retrieve_cpt_candidates_for_phrase_with_combined(q, top_k=top_k_per_phrase)
        for cand in candidates:
            cpt = (cand.get("CPT_Code") or "").strip()
            if not cpt:
                continue
            cs = cand["combined_score"]
            if cpt not in agg:
                agg[cpt] = {
                    "score_sum": 0.0,
                    "best_score": cs,
                    "causing_phrases": set(),
                    "best_excerpt": cand.get("text_excerpt",""),
                    "example_short": cand.get("Short_Descriptor","")
                }
            agg[cpt]["score_sum"] += cs
            if cs > agg[cpt]["best_score"]:
                agg[cpt]["best_score"] = cs
                agg[cpt]["best_excerpt"] = cand.get("text_excerpt","")
                agg[cpt]["example_short"] = cand.get("Short_Descriptor","")
            agg[cpt]["causing_phrases"].add(q)

    if not agg:
        return []

    out = []
    for cpt, info in agg.items():
        out.append({
            "CPT_Code": cpt,
            "score_sum": float(info["score_sum"]),
            "best_score": float(info["best_score"]),
            "causing_text_parts": list(info["causing_phrases"]),
            "example_short_descriptor": info["example_short"],
            "best_text_excerpt": info["best_excerpt"]
        })

    out.sort(key=lambda x: (-x["score_sum"], -x["best_score"]))
    return out[:max_global]

@dataclass
class VisitCode:
    code: str
    visit_type: str      # "office" or "preventive"
    new_est: str         # "new" or "est"
    age_min: int
    age_max: int
    time_min: Optional[int] = None
    time_max: Optional[int] = None

VISIT_CODES: List[VisitCode] = [
    VisitCode("99203", visit_type="office",    new_est="new", age_min=0,  age_max=120, time_min=30, time_max=44),
    VisitCode("99204", visit_type="office",    new_est="new", age_min=0,  age_max=120, time_min=45, time_max=59),
    VisitCode("99212", visit_type="office",    new_est="est", age_min=0,  age_max=120, time_min=10, time_max=19),
    VisitCode("99213", visit_type="office",    new_est="est", age_min=0,  age_max=120, time_min=20, time_max=29),
    VisitCode("99214", visit_type="office",    new_est="est", age_min=0,  age_max=120, time_min=30, time_max=39),
    VisitCode("99215", visit_type="office",    new_est="est", age_min=0,  age_max=120, time_min=40, time_max=300),
    VisitCode("99385", visit_type="preventive", new_est="new", age_min=18, age_max=39),
    VisitCode("99386", visit_type="preventive", new_est="new", age_min=40, age_max=64),
    VisitCode("99394", visit_type="preventive", new_est="est", age_min=12, age_max=17),
    VisitCode("99395", visit_type="preventive", new_est="est", age_min=18, age_max=39),
    VisitCode("99396", visit_type="preventive", new_est="est", age_min=40, age_max=64),
    VisitCode("99397", visit_type="preventive", new_est="est", age_min=65, age_max=120),
]

VISIT_CODE_SET = {vc.code for vc in VISIT_CODES}

def extract_age(note: str) -> Optional[int]:
    note = note.lower()
    patterns = [
        r'\b(\d{1,3})\s*-\s*year\s*-\s*old\b',
        r'\b(\d{1,3})\s*year[s]?\s*old\b',
        r'\b(\d{1,3})\s*yr[s]?\b',
        r'\b(\d{1,3})\s*y/o\b',
        r'age\s*[:\-]?\s*(\d{1,3})\b',
    ]
    for pat in patterns:
        m = re.search(pat, note)
        if m:
            age = int(m.group(1))
            if 0 < age < 120:
                return age
    return None

def estimate_age_from_ranges(note: str) -> Optional[int]:
    t = note.lower()
    if "18 - 39" in t or "18-39" in t:
        return 30
    if "40 - 64" in t or "40-64" in t:
        return 50
    if "12 - 17" in t or "12-17" in t:
        return 15
    if "65+" in t or "65 +" in t:
        return 70
    return None

def is_new_patient(note: str) -> Optional[bool]:
    text = note.lower()
    if "new patient" in text or "first visit" in text:
        return True
    if "established patient" in text or "follow-up" in text or "follow up" in text:
        return False
    return None

def is_preventive_visit(note: str) -> Optional[bool]:
    text = note.lower()
    preventive_keywords = [
        "annual physical", "annual exam", "wellness visit", "well-woman exam",
        "well woman exam", "well child", "preventive visit", "preventive exam",
        "routine physical", "checkup", "preventive medicine",
    ]
    if any(k in text for k in preventive_keywords):
        return True
    return None

def extract_time_minutes(note: str) -> Optional[int]:
    text = note.lower()
    patterns = [
        r'(\d{1,3})\s*(?:minute|minutes|min|mins)\b',
        r'(\d{1,3})\s*-\s*(?:minute|minutes)\b',
        r'total(?:\s+time)?\s+(?:of\s+)?(\d{1,3})\s*(?:minute|minutes|min|mins)\b',
    ]
    for pat in patterns:
        m = re.search(pat, text)
        if m:
            mins = int(m.group(1))
            if 1 <= mins <= 300:
                return mins
    return None

def pick_best_visit_code(
    age: Optional[int],
    is_new: Optional[bool],
    is_prev: Optional[bool],
    time_minutes: Optional[int]
) -> Optional[VisitCode]:
    candidates: List[VisitCode] = []

    if is_prev is True:
        visit_type = "preventive"
    elif is_prev is False:
        visit_type = "office"
    else:
        visit_type = "office"

    if is_new is True:
        new_est = "new"
    elif is_new is False:
        new_est = "est"
    else:
        new_est = "est"

    for vc in VISIT_CODES:
        if vc.visit_type != visit_type:
            continue
        if vc.new_est != new_est:
            continue
        if age is not None:
            if not (vc.age_min <= age <= vc.age_max):
                continue
        candidates.append(vc)

    if not candidates:
        return None

    if visit_type == "preventive":
        if age is not None:
            candidates.sort(key=lambda vc: abs((vc.age_min + vc.age_max) / 2 - age))
        return candidates[0]

    if time_minutes is not None:
        exact_matches = [
            vc for vc in candidates
            if vc.time_min is not None and vc.time_max is not None
            and vc.time_min <= time_minutes <= vc.time_max
        ]
        if exact_matches:
            exact_matches.sort(key=lambda vc: int(vc.code))
            return exact_matches[0]

        def time_mid(vc: VisitCode) -> float:
            if vc.time_min is not None and vc.time_max is not None:
                return (vc.time_min + vc.time_max) / 2.0
            return 999.0

        candidates.sort(key=lambda vc: abs(time_mid(vc) - time_minutes))
        return candidates[0]

    default_map = {
        ("office", "new"):  "99203",
        ("office", "est"):  "99213",
    }
    desired = default_map.get((visit_type, new_est))
    for vc in candidates:
        if vc.code == desired:
            return vc

    candidates.sort(key=lambda vc: int(vc.code))
    return candidates[0]

def select_best_visit_cpt(note_text: str) -> Dict[str, Any]:
    age = extract_age(note_text)
    if age is None:
        age = estimate_age_from_ranges(note_text)

    is_new = is_new_patient(note_text)
    is_prev = is_preventive_visit(note_text)
    time_min = extract_time_minutes(note_text)

    best = pick_best_visit_code(age, is_new, is_prev, time_min)

    selected = None
    if best:
        selected = {
            "code": best.code,
            "visit_type": best.visit_type,
            "new_est": best.new_est,
            "age_min": best.age_min,
            "age_max": best.age_max,
            "time_min": best.time_min,
            "time_max": best.time_max,
        }

    return {
        "parsed": {
            "age": age,
            "is_new_patient": is_new,
            "is_preventive_visit": is_prev,
            "time_minutes": time_min,
        },
        "selected_visit_cpt": selected,
    }

def passes_cpt_procedure_specific_gate(cpt_code: str, note_lower: str) -> bool:
    desc = CPT_CODE_SHORT_DESC.get(cpt_code, "").lower()

    if "biopsy" in desc:
        if not re.search(r'\bbiops(y|ies|ied)?\b|\bbx\b', note_lower):
            return False

    if "vaccine" in desc or "vacc " in desc or "vaccin" in desc:
        if not re.search(r'\bvaccine\b|\bshot\b|\bimmunization\b|\bimmunisation\b', note_lower):
            return False

    if "urinalysis" in desc or "urnls" in desc:
        if not re.search(r'\burinalysis\b|\bua\b|\bdipstick\b', note_lower):
            return False

    if "pregnancy test" in desc:
        if not re.search(r'pregnancy test|\bupt\b', note_lower):
            return False

    if "smear" in desc and "wet" in desc:
        if not re.search(r'wet mount|\bmicroscopy\b', note_lower):
            return False

    if "fecal" in desc and "blood" in desc:
        if not re.search(r'fecal occult|stool occult|stool test|fecal test', note_lower):
            return False

    return True

def run_full_llm_cpt_icd_pipeline(note_text: str,
                                  top_k_per_phrase: int = TOP_K,
                                  max_cpt_other_codes: int = 10,
                                  max_icd_codes: int = 10) -> Dict[str, Any]:
    note_clean = clean_text(note_text)
    note_tokens = set(tokenize_for_overlap(note_clean))
    note_lower = note_clean.lower()

    structured = extract_structured_from_note(note_clean)

    visit_info = select_best_visit_cpt(note_clean)
    visit_code_struct = visit_info["selected_visit_cpt"]

    cpt_candidates = extract_and_rank_top_weighted_cpt_from_structured(
        note_clean,
        structured=structured,
        top_k_per_phrase=top_k_per_phrase,
        max_global=50
    )

    cpt_other_codes = []
    for c in cpt_candidates:
        cpt = c["CPT_Code"]
        if not cpt:
            continue
        if cpt in VISIT_CODE_SET:
            continue

        kw_tokens = CPT_CODE_KEYWORDS.get(cpt, set())
        if kw_tokens:
            if len(kw_tokens & note_tokens) == 0:
                continue

        if not passes_cpt_procedure_specific_gate(cpt, note_lower):
            continue

        cpt_other_codes.append(c)

    cpt_other_codes = cpt_other_codes[:max_cpt_other_codes]

    explicit_icds = parse_icd_codes_from_note(note_clean)

    icd_codes = []
    for code in explicit_icds[:max_icd_codes]:
        desc = ICD_CODE_SHORT_DESC.get(code, "")
        icd_codes.append({
            "ICD_Code": code,
            "score_sum": 1.0,
            "best_score": 1.0,
            "causing_text_parts": ["explicit_in_note"],
            "example_short_descriptor": desc,
            "best_text_excerpt": desc
        })

    return {
        "structured_llm": structured,
        "visit_code": visit_code_struct,
        "visit_parsed": visit_info["parsed"],
        "cpt_other_codes": cpt_other_codes,
        "icd_codes": icd_codes,
    }

if __name__ == "__main__":
    PDF_PATH = "/content/Assignment_Obgyn.pdf"
    OUT_JSON = "/content/clinical_rag_outputs.json"

    reports = load_reports_from_pdf(PDF_PATH)

    if not reports:
        raise SystemExit(f"No reports found in PDF at: {PDF_PATH}")

    print(f"Found {len(reports)} reports in PDF")

    all_outputs: Dict[str, Any] = {}

    for idx, note_text in enumerate(reports, start=1):
        print(f"\n--- Processing report {idx} ---")
        try:
            result = run_full_llm_cpt_icd_pipeline(note_text)
        except Exception as e:
            print(f"Error processing report {idx}: {e}")
            result = {"error": str(e)}
        all_outputs[f"report_{idx}"] = result
        # print brief summary
        try:
            print(json.dumps({
                "report": idx,
                "structured": result.get("structured_llm", {}),
                "visit_code": result.get("visit_code"),
                "top_cpt_candidates": [c.get("CPT_Code") for c in result.get("cpt_other_codes", [])[:10]],
                "icd_codes": [icd.get("ICD_Code") for icd in result.get("icd_codes", [])]
            }, indent=2))
        except Exception:
            print("Could not print summary for report", idx)

    # save outputs
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(all_outputs, fh, ensure_ascii=False, indent=2)

    print(f"\nAll outputs written to: {OUT_JSON}")
