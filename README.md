# 📘 Clinical RAG Pipeline for OB/GYN Notes (FAISS + OpenRouter)

This README provides **end-to-end, step‑by‑step clarity** of the given Python script. It explains **every minor step**, design choice, data flow, and includes **Mermaid diagrams** so you can fully understand, debug, extend, or defend this system in reviews or research discussions.

---

## 1. 🎯 What This Project Does (High‑Level)

This pipeline:

1. Reads **OB/GYN outpatient clinical notes** from a PDF
2. Uses an **LLM (via OpenRouter)** to extract structured medical entities
3. Detects **ICD‑10 codes** directly from the note using regex
4. Builds a **CPT semantic retrieval system (RAG)** using:
   - Sentence Transformers
   - KeyBERT
   - FAISS vector database
5. Outputs **clean JSON** per report

This design mixes **deterministic logic + LLM reasoning + vector similarity**, which is ideal for clinical NLP where reliability matters.

---

## 2. 🧠 System Architecture (Bird’s‑Eye View)

```mermaid
flowchart TD
    A[PDF with OB/GYN Notes] --> B[PDF Text Extraction]
    B --> C[Split into Reports]
    C --> D[LLM Extraction via OpenRouter]
    C --> E[ICD Regex Parser]
    D --> F[Structured JSON]
    E --> F
    F --> G[Final Output JSON]
```

---

## 3. 📂 Inputs Required

### 3.1 PDF

```text
/content/Assignment_Obgyn.pdf
```

Contains multiple reports formatted as:

```
Report 1:
...
Report 2:
...
```

---

### 3.2 CPT Excel

```text
/content/ob_cpt_df.xlsx
```

**Required Columns**:
- `CPT Code`
- `Short Descriptor`

---

### 3.3 ICD Excel

```text
/content/ob_icd_df.xlsx
```

**Required Columns**:
- `ICD_code`
- `Full_description`

---

## 4. 📦 Libraries Used (and Why)

| Library | Purpose |
|------|--------|
| `pdfplumber` | Reliable medical PDF text extraction |
| `SentenceTransformer` | Clinical‑grade embeddings |
| `KeyBERT` | Keyword expansion for CPT descriptors |
| `FAISS` | Fast semantic retrieval |
| `nltk` | Stopwords + token processing |
| `requests` | OpenRouter API calls |

---

## 5. 🔤 Text Cleaning & Validation Logic

### `clean_text()`
Ensures:
- No NaNs
- No newlines
- No extra spaces

Used **everywhere** to prevent embedding noise.

---

### `is_meaningful_phrase()`
Filters phrases that are:
- Too short
- Only digits/symbols
- Only stopwords

This prevents garbage vectors from entering FAISS.

---

## 6. 🧬 CPT Knowledge Base Construction

### 6.1 Keyword Expansion with KeyBERT

Each CPT description is expanded into multiple phrases:

```text
"Remove Drug Implant Device"
→ [remove drug implant, drug implant device, implant]
```

This increases recall during retrieval.

---

### 6.2 Embedding Generation

```mermaid
flowchart LR
    A[CPT Short Descriptor] --> B[KeyBERT]
    B --> C[Expanded Phrases]
    C --> D[SentenceTransformer]
    D --> E[Vector Embeddings]
    E --> F[FAISS Index]
```

**Key details**:
- Model: `all-mpnet-base-v2`
- Batched encoding
- L2 normalization
- Inner Product similarity

---

## 7. 🔎 FAISS Vector Index

```python
faiss.normalize_L2(CPT_embeddings)
IndexFlatIP
```

**Why IP + normalized vectors?**
- Equivalent to cosine similarity
- Faster than L2 search

---

## 8. 🧾 ICD‑10 Code Detection (Deterministic)

### Regex Used
```regex
\b([A-TV-Z]\d{2}(?:\.\s*\d{1,3})?)\b
```

Matches:
- `O24.419`
- `Z34.01`
- `N39`

### Normalization
- Removes spaces
- Fixes dot formatting

This ensures ICD codes are **billing‑ready**.

---

## 9. 🤖 LLM‑Based Structured Extraction

### Prompt Design

System prompt enforces **clinical role**.
User prompt forces **strict JSON output**.

```json
{
  "diagnoses": [],
  "labs": [],
  "imaging": [],
  "vaccines": [],
  "procedures": [],
  "depression_screenings": []
}
```

---

### OpenRouter Call Flow

```mermaid
sequenceDiagram
    participant U as User Note
    participant L as OpenRouter LLM
    participant S as Script

    U->>S: Clinical Note
    S->>L: Prompt + Note
    L->>S: JSON Response
    S->>S: json.loads()
```

Temperature is **0.0** for deterministic output.

---

## 10. 📄 PDF Parsing Logic

### `load_reports_from_pdf()`

1. Extracts full text
2. Splits on `Report X:`
3. Removes irrelevant sections
4. Returns clean note blocks

This allows **multi‑report PDFs**.

---

## 11. 🧪 Main Execution Flow

```mermaid
flowchart TD
    A[Start Script] --> B[Load CPT Excel]
    B --> C[Build FAISS Index]
    C --> D[Load ICD Excel]
    D --> E[Read PDF]
    E --> F[Loop Reports]
    F --> G[LLM Extraction]
    F --> H[ICD Parsing]
    G --> I[Combine Output]
    H --> I
    I --> J[Write JSON File]
```

---

## 12. 📤 Output Format

```json
{
  "report_1": {
    "structured_llm": { ... },
    "icd_codes": ["O24.419"]
  }
}
```

Clean, audit‑friendly, and pipeline‑ready.

---


