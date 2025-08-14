# app.py - ClauseWise single-file Streamlit app (Granite via IBM watsonx REST)
import os
import re
import io
import json
import time
import tempfile
from pathlib import Path
from typing import List, Dict

import streamlit as st
from dotenv import load_dotenv
import requests
from pydantic import BaseModel

# Optional imports for file extraction and NER
try:
    import pdfplumber
except Exception:
    pdfplumber = None

try:
    import docx
except Exception:
    docx = None

# Transformers NER (optional; will download a small model the first time)
try:
    from transformers import pipeline
    _HAS_TRANSFORMERS = True
except Exception:
    _HAS_TRANSFORMERS = False

# ---------------------------
# Load environment variables
# ---------------------------
load_dotenv()
WX_API_KEY = os.getenv("WX_API_KEY")
WX_URL = os.getenv("WX_URL", "https://us-south.ml.cloud.ibm.com")
WX_PROJECT_ID = os.getenv("WX_PROJECT_ID")
GRANITE_MODEL = os.getenv("GRANITE_MODEL", "ibm-granite/granite-vision-3.3-2b")

_USE_GRANITE = bool(WX_API_KEY and WX_URL and WX_PROJECT_ID)

# ---------------------------
# Pydantic result schemas
# ---------------------------
class ClauseResult(BaseModel):
    original: str
    simplified: str
    entities: Dict[str, List[str]]

class DocResult(BaseModel):
    doc_type: str
    clauses: List[ClauseResult]

# ---------------------------
# Utility: Extract text from files
# ---------------------------
SUPPORTED = {".pdf", ".docx", ".txt"}

def extract_text(path: str) -> str:
    p = Path(path)
    suf = p.suffix.lower()
    if suf not in SUPPORTED:
        raise ValueError(f"Unsupported file type: {suf}")

    if suf == ".pdf":
        return _extract_pdf(path)
    if suf == ".docx":
        return _extract_docx(path)
    return p.read_text(encoding="utf-8", errors="ignore")

def _extract_pdf(path: str) -> str:
    if pdfplumber is None:
        # fallback: return notice
        return "[PDF extraction requires pdfplumber installed]"
    text_parts = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            txt = page.extract_text() or ""
            text_parts.append(txt)
    return "\n".join(text_parts)

def _extract_docx(path: str) -> str:
    if docx is None:
        return "[DOCX extraction requires python-docx installed]"
    d = docx.Document(path)
    return "\n".join(p.text for p in d.paragraphs if p.text.strip())

# ---------------------------
# Clause segmentation (heuristic)
# ---------------------------
HEADING = re.compile(r"(?m)^(?:\d+(?:\.\d+)*|[A-Z]{1,2}\.|Section\s+\d+|Clause\s+\d+)\s+.+$")
SENTENCE_END = re.compile(r"(?<=[.;:])\s+(?=[A-Z0-9])")
BULLETS = re.compile(r"(?m)^\s*[-•*]\s+")

def split_into_clauses(text: str, min_len: int = 120) -> List[str]:
    blocks = re.split(HEADING, text) if HEADING.search(text) else [text]
    clauses = []
    for b in blocks:
        parts = re.split(BULLETS, b)
        for part in parts:
            sentences = re.split(SENTENCE_END, part)
            buf = ""
            for s in sentences:
                s = s.strip()
                if not s:
                    continue
                if len(buf) + len(s) < min_len:
                    buf = (buf + " " + s).strip()
                else:
                    if buf:
                        clauses.append(buf)
                    buf = s
            if buf:
                clauses.append(buf)
    clauses = [c.strip() for c in clauses if len(c.split()) > 6]
    # dedupe adjacent duplicates
    dedup = []
    for c in clauses:
        if not dedup or c != dedup[-1]:
            dedup.append(c)
    return dedup

# ---------------------------
# NER (optional HF pipeline)
# ---------------------------
_NER_PIPE = None
def _get_ner_pipeline():
    global _NER_PIPE
    if _NER_PIPE is None:
        if not _HAS_TRANSFORMERS:
            return None
        try:
            _NER_PIPE = pipeline("token-classification", model="dslim/bert-base-NER", aggregation_strategy="simple")
        except Exception:
            _NER_PIPE = None
    return _NER_PIPE

def extract_entities(text: str) -> Dict[str, List[str]]:
    nlp = _get_ner_pipeline()
    if nlp is None:
        # fallback: simple regex extraction of caps/dates/amounts
        parties = re.findall(r"\b[A-Z][a-zA-Z]{2,}(?:\s+[A-Z][a-zA-Z]{2,})?\b", text)
        dates = re.findall(r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b", text)
        amounts = re.findall(r"\b\$\d+(?:,\d{3})*(?:\.\d{2})?\b", text)
        out = {}
        if parties:
            out["PARTY"] = sorted(set(parties))[:6]
        if dates:
            out["DATE"] = sorted(set(dates))
        if amounts:
            out["AMOUNT"] = sorted(set(amounts))
        return out
    try:
        ents = nlp(text[:4000])
    except Exception:
        return {}
    out = {}
    for e in ents:
        label = e.get("entity_group", "MISC")
        value = e.get("word", "").strip()
        if value:
            out.setdefault(label, []).append(value)
    for k in list(out.keys()):
        out[k] = sorted(set(out[k]))
    return out

# ---------------------------
# IBM watsonx (Granite) calls via IAM token
# ---------------------------
def _get_iam_token(apikey: str) -> str:
    url = "https://iam.cloud.ibm.com/identity/token"
    headers = {"Content-Type": "application/x-www-form-urlencoded"}
    data = {
        "grant_type": "urn:ibm:params:oauth:grant-type:apikey",
        "apikey": apikey
    }
    r = requests.post(url, headers=headers, data=data, timeout=15)
    r.raise_for_status()
    return r.json()["access_token"]

def _call_granite_text(prompt: str, max_tokens: int = 512) -> str:
    token = _get_iam_token(WX_API_KEY)
    base = WX_URL.rstrip('/')
    endpoint = f"{base}/ml/v1/generation"
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": GRANI_TE_MODEL_ID(),
        "project": WX_PROJECT_ID,
        "input": prompt,
        "parameters": {
            "max_new_tokens": max_tokens,
            "temperature": 0.2,
            "decoding_method": "greedy"
        }
    }
    # retries for transient failures
    for attempt in range(3):
        try:
            r = requests.post(endpoint, headers=headers, json=payload, timeout=60)
            r.raise_for_status()
            data = r.json()
            # try common fields
            if isinstance(data, dict):
                if "results" in data and isinstance(data["results"], list) and data["results"]:
                    res0 = data["results"][0]
                    return res0.get("output_text") or res0.get("generated_text") or res0.get("text") or json.dumps(res0)
                if "output" in data:
                    return str(data["output"])
            return json.dumps(data)
        except Exception as e:
            if attempt < 2:
                time.sleep(1 + attempt*2)
                continue
            # final raise so UI can show error
            raise

def GRANI_TE_MODEL_ID():
    # use env var GRANITE_MODEL if set; else default
    return os.getenv("GRANITE_MODEL", GRANITE_MODEL)

# ---------------------------
# Simplifier wrapper
# ---------------------------
_SYSTEM = (
    "You simplify legal clauses without changing meaning.\n"
    "- Keep facts, parties, amounts, dates intact.\n"
    "- Replace jargon with plain language.\n"
    "- If uncertain, explicitly say what is unclear.\n"
)
_PROMPT_TMPL = (
    "{system}\n\n"
    "Clause:\n\"\"\"{clause}\"\"\"\n\n"
    "Rewrite in plain English. Then list bullet points for: Key obligations, Parties, Deadlines, Exceptions.\n"
)

def _local_simplify(clause: str) -> str:
    s = clause.strip()
    s = re.sub(r"\bshall\b", "must", s, flags=re.I)
    s = re.sub(r"\bhereunder\b", "under this agreement", s, flags=re.I)
    if len(s) > 800:
        s = s[:800] + " …"
    bullets = []
    for p in re.split(r"(?<=[.!?])\s+", s):
        p = p.strip()
        if p:
            bullets.append("- " + p)
    return "**Plain-English (fallback):**\n" + "\n".join(bullets[:6])

def simplify_clause(clause: str) -> str:
    if _USE_GRANITE:
        try:
            prompt = _PROMPT_TMPL.format(system=_SYSTEM, clause=clause)
            return _call_granite_text(prompt, max_tokens=512)
        except Exception as e:
            return f"[Granite error: {e}]\n\n" + _local_simplify(clause)
    else:
        return _local_simplify(clause)

# ---------------------------
# Document classification (rules + optional granite)
# ---------------------------
_FEWSHOT = (
    "Decide the document type from: NDA | Lease | Employment | Service Agreement | Other.\n"
    "Respond ONLY with the label.\n\n"
    "Text: \"This Non-Disclosure Agreement (NDA) is entered into between...\"\nLabel: NDA\n\n"
    "Text: \"The Landlord agrees to lease the premises located at...\"\nLabel: Lease\n\n"
    "Text: \"This Employment Agreement is made between Employer and Employee...\"\nLabel: Employment\n\n"
    "Text: \"This Master Services Agreement (MSA) governs the services...\"\nLabel: Service Agreement\n"
)

def _rules_classify(text: str) -> str:
    t = text.lower()
    if any(k in t for k in ["non-disclosure", "confidential information", "nda"]):
        return "NDA"
    if "lease" in t or "landlord" in t or "tenant" in t:
        return "Lease"
    if "employment" in t or "employee" in t or "employer" in t:
        return "Employment"
    if "services" in t or "statement of work" in t or "msa" in t:
        return "Service Agreement"
    return "Other"

def classify_document(full_text: str) -> str:
    if _USE_GRANITE:
        try:
            token = _get_iam_token(WX_API_KEY)
            base = WX_URL.rstrip('/')
            endpoint = f"{base}/ml/v1/generation"
            headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
            prompt = _FEWSHOT + f"\n\nText: \"{full_text[:3500]}\"\nLabel:"
            payload = {"model": GRANI_TE_MODEL_ID(), "project": WX_PROJECT_ID, "input": prompt, "parameters": {"max_new_tokens": 8, "temperature": 0.0}}
            r = requests.post(endpoint, headers=headers, json=payload, timeout=30)
            r.raise_for_status()
            data = r.json()
            if "results" in data and data["results"]:
                out = data["results"][0].get("output_text") or data["results"][0].get("generated_text") or ""
                out = re.sub(r"\s+", " ", out).strip()
                for label in ["NDA", "Lease", "Employment", "Service Agreement", "Other"]:
                    if label.lower() in out.lower():
                        return label
        except Exception:
            pass
    return _rules_classify(full_text)

# ---------------------------
# Streamlit UI
# ---------------------------
st.set_page_config(page_title="ClauseWise — Legal Document Analyzer", layout="wide", page_icon="⚖️")

CUSTOM_CSS = """
<style>
    .main-title {text-align:center; font-size: 2.0rem; color:#1B4F72; font-weight:700;}
    .sub-title {text-align:center; color:#154360; margin-top:-8px;}
    .metric-card {border-radius: 12px; padding:12px; background:#F7FBFF; border:1px solid #E1EEF9;}
    .footer {text-align:center; color:#7B8A8B; font-size:0.9rem; margin-top:1.2rem;}
    .small {font-size:0.92rem; color:#566573}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
st.markdown("<div class='main-title'>ClauseWise ⚖️</div>", unsafe_allow_html=True)
st.markdown("<div class='sub-title'>Simplify • Extract • Classify • Explain</div>", unsafe_allow_html=True)
st.divider()

st.sidebar.header("Options")
max_clauses = st.sidebar.slider("Max clauses to process", min_value=3, max_value=200, value=40, step=5)
show_entities = st.sidebar.checkbox("Show entities", value=True)
st.sidebar.markdown("Granite enabled: **%s**" % ("Yes" if _USE_GRANITE else "No"))

left, right = st.columns([2,1])
with left:
    uploaded = st.file_uploader("Upload a legal document (PDF, DOCX, TXT)", type=["pdf","docx","txt"], accept_multiple_files=False)
with right:
    if st.button("Load demo sample"):
        # simple built-in demo text
        demo_text = (
            "THIS NON-DISCLOSURE AGREEMENT (NDA) is entered into by the Parties. "
            "Confidentiality: The Receiving Party shall maintain confidentiality. "
            "Payment: The Provider will be paid $10,000 on 01/01/2025. "
            "Term: This Agreement shall commence on the Effective Date and continue for two years. "
        )
        st.session_state["_demo_text"] = demo_text
        st.success("Demo loaded — scroll down to process.")

if uploaded:
    # persist to temp file
    with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded.name).suffix) as tmp:
        tmp.write(uploaded.read())
        tmp_path = tmp.name
    raw_text = ""
    with st.spinner("Extracting text..."):
        try:
            raw_text = extract_text(tmp_path)
        except Exception as e:
            raw_text = f"[Extraction error: {e}]"
elif st.session_state.get("_demo_text"):
    raw_text = st.session_state.get("_demo_text")
else:
    raw_text = None

if not raw_text:
    st.info("Upload a document or load demo to start analysis.")
else:
    st.markdown("---")
    st.subheader("Document preview")
    st.write(raw_text[:4000] + ("..." if len(raw_text) > 4000 else ""))

    # classify & segment & process
    with st.spinner("Classifying and segmenting..."):
        doc_type = classify_document(raw_text)
        clauses = split_into_clauses(raw_text)[:max_clauses]

    st.markdown("<div class='metric-card'>📄 <b>Type</b>: %s &nbsp;&nbsp; 🧩 Clauses: %d</div>" % (doc_type, len(clauses)), unsafe_allow_html=True)

    results = []
    prog = st.progress(0)
    for i, clause in enumerate(clauses, start=1):
        try:
            simplified = simplify_clause(clause)
        except Exception as e:
            simplified = f"[Error simplifying: {e}]\n\n" + _local_simplify(clause)
        entities = extract_entities(clause) if show_entities else {}
        results.append(ClauseResult(original=clause, simplified=simplified, entities=entities))
        prog.progress(i/len(clauses))
    prog.empty()

    st.subheader("Results (first 20 shown)")
    for i, r in enumerate(results[:20], start=1):
        st.markdown(f"### Clause {i}")
        with st.expander("Original"):
            st.write(r.original)
        with st.expander("Simplified"):
            st.write(r.simplified)
        if show_entities:
            st.write("Entities:")
            st.json(r.entities)

    # download JSON
    doc_res = DocResult(doc_type=doc_type, clauses=results)
    st.download_button("Download analysis (JSON)", data=json.dumps(doc_res.model_dump(), ensure_ascii=False, indent=2),
                       file_name="clausewise_result.json", mime="application/json")

st.markdown("<div class='footer'>Built with Streamlit — Granite via IBM watsonx.ai (if configured)</div>", unsafe_allow_html=True)
