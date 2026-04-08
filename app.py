from io import BytesIO
from typing import Optional

import streamlit as st

from model_utils import analyze_resume, load_train


st.set_page_config(page_title="Ryze | Resume Analysis", page_icon="R", layout="centered")


def _inject_styles() -> None:
    st.markdown(
        """
        <style>
            .main-card {
                padding: 1.2rem 1.2rem 0.8rem 1.2rem;
                border: 1px solid #e7e7e7;
                border-radius: 12px;
                background: #ffffff;
            }
            .result-card {
                border: 1px solid #ececec;
                border-radius: 10px;
                padding: 0.9rem 1rem;
                margin-bottom: 0.8rem;
                background: #fafafa;
            }
            .loading-overlay {
                position: fixed;
                top: 0;
                left: 0;
                width: 100vw;
                height: 100vh;
                background: rgba(30, 30, 30, 0.25);
                display: flex;
                justify-content: center;
                align-items: center;
                z-index: 99999;
            }
            .loading-content {
                background: #111;
                color: #fff;
                padding: 14px 18px;
                border-radius: 10px;
                display: flex;
                align-items: center;
                gap: 10px;
                font-size: 14px;
            }
            .spinner {
                width: 18px;
                height: 18px;
                border: 3px solid rgba(255, 255, 255, 0.35);
                border-top-color: #fff;
                border-radius: 50%;
                animation: spin 0.8s linear infinite;
            }
            @keyframes spin {
                to { transform: rotate(360deg); }
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner=False)
def _get_models():
    return load_train(force_retrain=False)


def _extract_resume_text(uploaded_file) -> str:
    filename = uploaded_file.name.lower()
    file_bytes = uploaded_file.getvalue()

    if filename.endswith(".txt"):
        return file_bytes.decode("utf-8", errors="ignore")

    if filename.endswith(".pdf"):
        from pypdf import PdfReader

        reader = PdfReader(BytesIO(file_bytes))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(pages)

    if filename.endswith(".docx"):
        from docx import Document

        doc = Document(BytesIO(file_bytes))
        return "\n".join(p.text for p in doc.paragraphs)

    raise ValueError("Not supported. Must be .txt, .pdf, or .docx.")


def _put_overlay(placeholder: st.delta_generator.DeltaGenerator, show: bool) -> None:
    if show:
        placeholder.markdown(
            """
            <div class="loading-overlay">
                <div class="loading-content">
                    <div class="spinner"></div>
                    <span>Analyzing resume...</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        placeholder.empty()


def _validate_input(uploaded_file, job_description: str) -> Optional[str]:
    if uploaded_file is None:
        return "Please upload a resume file."
    if not job_description or len(job_description.strip()) < 30:
        return "Job description too short (must be at least 30 characters)."
    return None


def main():
    _inject_styles()

    st.markdown("![Ryze Logo](app/static/logo-ryze.png)")
    st.subheader("Analyze your SWE resume against a job description")

    with st.form("analyze_form"):
        uploaded_file = st.file_uploader(
            "Upload your resume",
            type=["txt", "pdf", "docx"],
            help="Supported formats: TXT, PDF, DOCX",
        )
        job_description = st.text_area(
            "Paste job description",
            height=220,
            placeholder="Paste full SWE job description here...",
        )
        submitted = st.form_submit_button("Submit", use_container_width=True)

    if submitted:
        vd_error = _validate_input(uploaded_file, job_description)
        if vd_error:
            st.error(vd_error)
            return

        overlay = st.empty()
        _put_overlay(overlay, True)
        try:
            resume_text = _extract_resume_text(uploaded_file)
            models = _get_models()
            result = analyze_resume(resume_text=resume_text, job_description=job_description, models=models)
        except Exception as exc:
            _put_overlay(overlay, False)
            st.error(f"Analysis failed: {exc}")
            return

        _put_overlay(overlay, False)
        st.markdown("<br><hr><br>", unsafe_allow_html=True)
        st.subheader("Results")
        st.markdown(
            f"""
            <div class="result-card">
                <b>Predicted SWE Category:</b> {result["pred_cat"]}<br/>
                <b>Resume Relevance to JD:</b> {result["relev_percent"]:.2f}%
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("**Top resumes that match the job description (by relevance score):**")
        for match in result["top_matches"]:
            keyword_text = ", ".join(match["keywords"]) if match["keywords"] else ""
            if keyword_text == "":
                continue
            st.markdown(
                f"""
                <div class="result-card">
                    <b>#{match["rank"]}</b> &nbsp; | &nbsp;
                    <b>Category:</b> {match["category"]} &nbsp; | &nbsp;
                    <b>JD Match:</b> {match["jd_match_percent"]:.2f}%<br/>
                    <b>Relevant Keywords:</b> {keyword_text}
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("**Suggested improvements:**")
        for suggestion in result["suggestions"]:
            st.markdown(f"- {suggestion}", unsafe_allow_html=True)


if __name__ == "__main__":
    main()
