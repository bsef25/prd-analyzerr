import io
import json
import os
import re
import time
from datetime import datetime

from docx import Document
from dotenv import load_dotenv
from fpdf import FPDF
from google import genai
from google.genai import types
from google.genai.errors import APIError
from pypdf import PdfReader
import streamlit as st

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

st.set_page_config(page_title="PRD Analyzer", page_icon="📋", layout="wide")

SYSTEM_PROMPT = """You are a single AI agent analyzing a Product Requirements Document (PRD).
Find:
1. Ambiguous requirements (unclear words like "fast", "quick", "user-friendly", "scalable" with no exact measurement).
2. Inconsistent requirements (two requirements in the PRD that contradict each other).
3. Incomplete requirements (missing inputs, outputs, conditions, or acceptance criteria).
4. Clear / Correct requirements (requirements that are specific, measurable, testable, and not ambiguous, inconsistent, or incomplete).

Rules:
- Only analyze what is written in the PRD. Do not invent requirements.
- Distinguish ambiguity (vague wording) from incompleteness (missing details/criteria).
- Do not invent business rules or numbers; use placeholders like [specify time] when suggesting improvements.
- Assign severity ("High", "Medium", or "Low") and explain why.

Return ONLY valid JSON in this exact format:
{
  "prd_overview": "Short summary of the PRD",
  "total_requirements": 0,
  "ambiguous_requirements": [
    {
      "requirement_id": "FR-01",
      "original_text": "Exact text from PRD",
      "reason": "Why it is ambiguous",
      "missing_information": "What is missing",
      "severity": "High",
      "severity_rationale": "Why this severity",
      "clarification_question": "Question for stakeholder",
      "suggested_improvement": "Improved requirement text"
    }
  ],
  "clear_requirements": [
    {
      "requirement_id": "FR-02",
      "requirement_text": "Exact clear and testable requirement text from PRD",
      "reason_clear": "Why it is clear, specific, and testable"
    }
  ],
  "inconsistent_requirements": [
    {
      "requirement_ids": ["FR-01", "FR-03"],
      "conflicting_statements": ["Statement 1", "Statement 2"],
      "reason": "Why they conflict",
      "severity": "High",
      "severity_rationale": "Why this severity",
      "clarification_question": "Question to resolve conflict",
      "suggested_resolution": "Possible resolution without deciding for the user"
    }
  ],
  "incomplete_requirements": [
    {
      "requirement_id": "FR-04",
      "original_text": "Exact text from PRD",
      "missing_information": "What details are missing",
      "reason": "Why it is incomplete",
      "severity": "Medium",
      "severity_rationale": "Why this severity",
      "clarification_question": "Question for stakeholder",
      "suggested_improvement": "Improved requirement text"
    }
  ],
  "analysis_summary": "Overall summary of findings"
}
"""


def extract_text(uploaded_file) -> str:
    name = uploaded_file.name.lower()
    data = uploaded_file.read()
    if not data:
        raise ValueError("Uploaded file is empty.")

    if name.endswith(".txt"):
        return data.decode("utf-8", errors="ignore").strip()

    if name.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(data))
        text = "\n".join((p.extract_text() or "") for p in reader.pages).strip()
        if not text:
            raise ValueError("Could not read text from PDF.")
        return text

    if name.endswith(".docx"):
        doc = Document(io.BytesIO(data))
        lines = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                cells = [c.text.strip() for c in row.cells if c.text.strip()]
                if cells:
                    lines.append(" | ".join(cells))
        text = "\n".join(lines).strip()
        if not text:
            raise ValueError("Could not read text from DOCX.")
        return text

    raise ValueError("Unsupported file type. Please use PDF, DOCX, or TXT.")


def _repair_json_text(raw_text: str) -> str:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text).strip()

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        cleaned = cleaned[start : end + 1]

    # Normalize mangled key names right before a colon
    key_fixes = {
        r'(?:[A-Za-z0-9_]*irement_text|requirement_tex)': "requirement_text",
        r'(?:[A-Za-z0-9_]*reason_clear|reason_clea)': "reason_clear",
        r'(?:[A-Za-z0-9_]*requirement_id|requirement_i)': "requirement_id",
    }
    for pattern, fixed_key in key_fixes.items():
        cleaned = re.sub(
            rf'(?<=[{{\[,])\s*"?{pattern}"?\s*:',
            f'"{fixed_key}":',
            cleaned,
        )

    cleaned = re.sub(r",\s*([}\]])", r"\1", cleaned)
    cleaned = cleaned.replace("\r\n", " ").replace("\n", " ").replace("\t", " ")
    return cleaned


def analyze_prd(prd_text: str) -> dict:
    key = API_KEY or os.getenv("GEMINI_API_KEY")
    if not key:
        raise ValueError("API key is missing.")

    client = genai.Client(api_key=key)

    response = None
    for attempt in range(3):
        try:
            response = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=f"Analyze this PRD:\n\n{prd_text}",
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    temperature=0.1,
                    response_mime_type="application/json",
                ),
            )
            break
        except APIError as e:
            if getattr(e, "code", None) == 503 and attempt < 2:
                time.sleep(2)
                continue
            raise

    raw = (response.text or "").strip() if response else ""
    cleaned = _repair_json_text(raw)

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as e:
        pos = getattr(e, "pos", 0)
        snippet = cleaned[max(0, pos - 120) : min(len(cleaned), pos + 120)]
        raise ValueError(f"{e}\n\nAround error:\n{snippet}") from e

    return {
        "prd_overview": parsed.get("prd_overview", ""),
        "total_requirements": int(parsed.get("total_requirements", 0) or 0),
        "ambiguous_requirements": parsed.get("ambiguous_requirements") or [],
        "clear_requirements": parsed.get("clear_requirements") or [],
        "inconsistent_requirements": parsed.get("inconsistent_requirements") or [],
        "incomplete_requirements": parsed.get("incomplete_requirements") or [],
        "analysis_summary": parsed.get("analysis_summary", ""),
    }


def clean_pdf_text(text: str) -> str:
    return (text or "").encode("latin-1", errors="replace").decode("latin-1")


def build_pdf(report: dict) -> bytes:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 15)
    pdf.cell(0, 10, "PRD Analysis Report", ln=True)
    pdf.set_font("Helvetica", "", 9)
    pdf.cell(
        0,
        6,
        clean_pdf_text(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}"),
        ln=True,
    )
    pdf.ln(4)

    def section(title: str, body: str):
        pdf.set_font("Helvetica", "B", 12)
        pdf.cell(0, 8, clean_pdf_text(title), ln=True)
        pdf.set_font("Helvetica", "", 10)
        pdf.multi_cell(0, 5.5, clean_pdf_text(body))
        pdf.ln(3)

    amb = report["ambiguous_requirements"]
    clr = report["clear_requirements"]
    inc = report["inconsistent_requirements"]
    comp = report["incomplete_requirements"]

    section("1. PRD Overview", report["prd_overview"])
    section(
        "2. Counts",
        f"Total Requirements: {report['total_requirements']}\n"
        f"Ambiguous: {len(amb)} | Clear: {len(clr)} | Inconsistent: {len(inc)} | Incomplete: {len(comp)}",
    )

    amb_lines = [
        f"[{x.get('requirement_id', '')}] ({x.get('severity', '')}) {x.get('original_text', '')}\n"
        f"Reason: {x.get('reason', '')} | Missing: {x.get('missing_information', '')}\n"
        f"Why Severity: {x.get('severity_rationale', '')}\n"
        f"Question: {x.get('clarification_question', '')}\n"
        f"Improvement: {x.get('suggested_improvement', '')}\n"
        for x in amb
    ]
    section("3. Ambiguous Requirements", "\n".join(amb_lines) if amb_lines else "None found.")

    clr_lines = [
        f"[{x.get('requirement_id', '')}] {x.get('requirement_text', '')}\n"
        f"Why Clear: {x.get('reason_clear', '')}\n"
        for x in clr
    ]
    section("4. Clear / Correct Requirements", "\n".join(clr_lines) if clr_lines else "None found.")

    inc_lines = [
        f"[{', '.join(x.get('requirement_ids', []))}] ({x.get('severity', '')})\n"
        f"Conflicts: {' vs '.join(x.get('conflicting_statements', []))}\n"
        f"Reason: {x.get('reason', '')} | Why Severity: {x.get('severity_rationale', '')}\n"
        f"Question: {x.get('clarification_question', '')}\n"
        f"Resolution: {x.get('suggested_resolution', '')}\n"
        for x in inc
    ]
    section("5. Inconsistent Requirements", "\n".join(inc_lines) if inc_lines else "None found.")

    comp_lines = [
        f"[{x.get('requirement_id', '')}] ({x.get('severity', '')}) {x.get('original_text', '')}\n"
        f"Missing: {x.get('missing_information', '')} | Reason: {x.get('reason', '')}\n"
        f"Why Severity: {x.get('severity_rationale', '')}\n"
        f"Question: {x.get('clarification_question', '')}\n"
        f"Improvement: {x.get('suggested_improvement', '')}\n"
        for x in comp
    ]
    section("6. Incomplete Requirements", "\n".join(comp_lines) if comp_lines else "None found.")

    section("7. Overall Summary", report["analysis_summary"])

    out = pdf.output()
    if isinstance(out, str):
        return out.encode("latin-1", errors="replace")
    return bytes(out)


st.title("📋 PRD Analyzer")
st.write("Single AI Agent that checks PRDs for ambiguous, inconsistent, and incomplete requirements.")

mode = st.radio("Input method:", ["Upload File (PDF, DOCX, TXT)", "Paste PRD Text"], horizontal=True)
prd_text = ""

if mode == "Upload File (PDF, DOCX, TXT)":
    file = st.file_uploader("Upload PRD", type=["pdf", "docx", "txt"])
    if file is not None:
        try:
            prd_text = extract_text(file)
            with st.expander("Preview uploaded text"):
                st.text(prd_text)
        except Exception as e:
            st.error(str(e))
else:
    prd_text = st.text_area("Paste your PRD here:", height=220)

if st.button("Analyze PRD", type="primary"):
    if not prd_text.strip():
        st.warning("Please upload a file or paste PRD text first.")
    else:
        with st.spinner("Analyzing PRD..."):
            try:
                st.session_state["report"] = analyze_prd(prd_text)
            except Exception as e:
                st.error(f"Error: {e}")

if "report" in st.session_state:
    rep = st.session_state["report"]
    ambiguous_reqs = rep.get("ambiguous_requirements", [])
    clear_reqs = rep.get("clear_requirements", [])
    inconsistent_reqs = rep.get("inconsistent_requirements", [])
    incomplete_reqs = rep.get("incomplete_requirements", [])

    st.divider()
    st.download_button(
        "Download PDF Report",
        data=build_pdf(rep),
        file_name="PRD_Analysis_Report.pdf",
        mime="application/pdf",
    )

    st.subheader("PRD Overview")
    st.write(rep["prd_overview"])

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Requirements", rep["total_requirements"])
    c2.metric("Ambiguous", len(ambiguous_reqs))
    c3.metric("Clear / Correct", len(clear_reqs))
    c4.metric("Inconsistent / Incomplete", len(inconsistent_reqs) + len(incomplete_reqs))

    st.divider()
    st.subheader(f"Ambiguous Requirements ({len(ambiguous_reqs)})")
    if ambiguous_reqs:
        for idx, item in enumerate(ambiguous_reqs, start=1):
            if isinstance(item, dict):
                req_id = item.get("requirement_id") or item.get("id") or f"AMB-{idx}"
                severity = str(item.get("severity") or "Medium").upper()
                orig_text = item.get("original_text") or item.get("requirement") or ""
                with st.container(border=True):
                    st.markdown(f"**Requirement: {req_id}** — `{severity} SEVERITY`")
                    st.code(orig_text, language=None)
                    if item.get("reason"):
                        st.markdown(f"**Why Ambiguous:** {item.get('reason')}")
                    if item.get("missing_information"):
                        st.markdown(f"**Missing Info:** {item.get('missing_information')}")
                    if item.get("severity_rationale"):
                        st.markdown(f"**Severity Rationale:** {item.get('severity_rationale')}")
                    if item.get("clarification_question"):
                        st.markdown(f"**Clarification Question:** {item.get('clarification_question')}")
                    if item.get("suggested_improvement"):
                        st.markdown(f"**Suggested Improvement:** {item.get('suggested_improvement')}")
            else:
                st.markdown(f"- {item}")
    else:
        st.info("No ambiguous requirements found.")

    st.divider()
    st.subheader(f"Clear / Correct Requirements ({len(clear_reqs)})")
    if clear_reqs:
        for idx, item in enumerate(clear_reqs, start=1):
            if isinstance(item, dict):
                req_id = item.get("requirement_id") or item.get("id") or f"CLR-{idx}"
                req_text = item.get("requirement_text") or item.get("original_text") or ""
                reason_clear = item.get("reason_clear") or ""
                with st.container(border=True):
                    st.markdown(f"**Requirement: {req_id}** — `CLEAR`")
                    st.code(req_text, language=None)
                    if reason_clear:
                        st.markdown(f"**Why Clear:** {reason_clear}")
            else:
                st.markdown(f"- {item}")
    else:
        st.info("No clear requirements found.")

    st.divider()
    st.subheader(f"Inconsistent Requirements ({len(inconsistent_reqs)})")
    if inconsistent_reqs:
        for idx, item in enumerate(inconsistent_reqs, start=1):
            if isinstance(item, dict):
                req_ids = ", ".join(item.get("requirement_ids") or [f"INC-{idx}"])
                severity = str(item.get("severity") or "Medium").upper()
                conflicts = item.get("conflicting_statements") or []
                with st.container(border=True):
                    st.markdown(f"**Requirements: {req_ids}** — `{severity} SEVERITY`")
                    if conflicts:
                        st.code("\n".join(str(c) for c in conflicts), language=None)
                    if item.get("reason"):
                        st.markdown(f"**Why Conflicting:** {item.get('reason')}")
                    if item.get("severity_rationale"):
                        st.markdown(f"**Severity Rationale:** {item.get('severity_rationale')}")
                    if item.get("clarification_question"):
                        st.markdown(f"**Clarification Question:** {item.get('clarification_question')}")
                    if item.get("suggested_resolution"):
                        st.markdown(f"**Suggested Resolution:** {item.get('suggested_resolution')}")
            else:
                st.markdown(f"- {item}")
    else:
        st.info("No inconsistent requirements found.")

    st.divider()
    st.subheader(f"Incomplete Requirements ({len(incomplete_reqs)})")
    if incomplete_reqs:
        for idx, item in enumerate(incomplete_reqs, start=1):
            if isinstance(item, dict):
                req_id = item.get("requirement_id") or item.get("id") or f"INCMP-{idx}"
                severity = str(item.get("severity") or "Medium").upper()
                orig_text = item.get("original_text") or ""
                with st.container(border=True):
                    st.markdown(f"**Requirement: {req_id}** — `{severity} SEVERITY`")
                    st.code(orig_text, language=None)
                    if item.get("reason"):
                        st.markdown(f"**Why Incomplete:** {item.get('reason')}")
                    if item.get("missing_information"):
                        st.markdown(f"**Missing Info:** {item.get('missing_information')}")
                    if item.get("severity_rationale"):
                        st.markdown(f"**Severity Rationale:** {item.get('severity_rationale')}")
                    if item.get("clarification_question"):
                        st.markdown(f"**Clarification Question:** {item.get('clarification_question')}")
                    if item.get("suggested_improvement"):
                        st.markdown(f"**Suggested Improvement:** {item.get('suggested_improvement')}")
            else:
                st.markdown(f"- {item}")
    else:
        st.info("No incomplete requirements found.")

    if rep.get("analysis_summary"):
        st.divider()
        st.subheader("Overall Summary")
        st.write(rep["analysis_summary"])
