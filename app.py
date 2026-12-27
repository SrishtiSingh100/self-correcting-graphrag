import json
import tempfile
from pathlib import Path

import streamlit as st

from src.pipeline import SelfCorrectingGraphRAG
from src.config import GROQ_MODEL

st.set_page_config(page_title="Self-Correcting GraphRAG", page_icon="🧠", layout="wide")
st.title("Self-Correcting GraphRAG")
st.caption("Knowledge Graph retrieval · Hybrid search · Evidence verification · Self-correction")

if "pipeline" not in st.session_state:
    st.session_state.pipeline = None

with st.sidebar:
    st.header("Configuration")
    st.caption(f"Configured model: `{GROQ_MODEL}`")
    st.info("Set GROQ_API_KEY and GROQ_MODEL in your .env file before starting the app.")
    if st.button("Initialize / reconnect pipeline", use_container_width=True):
        try:
            st.session_state.pipeline = SelfCorrectingGraphRAG()
            st.success("Pipeline initialized.")
        except Exception as exc:
            st.error(str(exc))

pipeline = st.session_state.pipeline

st.subheader("1. Upload enterprise documents")
uploads = st.file_uploader("Upload PDF or TXT files", type=["pdf", "txt"], accept_multiple_files=True)
if st.button("Process uploaded documents", type="primary", disabled=not uploads):
    if pipeline is None:
        st.error("Initialize the pipeline from the sidebar first.")
    else:
        progress = st.progress(0)
        for index, uploaded in enumerate(uploads):
            suffix = Path(uploaded.name).suffix.lower()
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(uploaded.getbuffer())
                temp_path = tmp.name
            try:
                with st.spinner(f"Processing {uploaded.name}..."):
                    stats = pipeline.upload_document(temp_path)
                st.success(f"{uploaded.name}: {stats['chunks']} chunks, {stats['new_triplets']} triplets extracted.")
            except Exception as exc:
                st.error(f"Could not process {uploaded.name}: {exc}")
            finally:
                Path(temp_path).unlink(missing_ok=True)
            progress.progress((index + 1) / len(uploads))

if pipeline:
    c1, c2, c3 = st.columns(3)
    c1.metric("Document chunks", len(pipeline.chunks))
    c2.metric("Knowledge Graph triplets", len(pipeline.triplets))
    c3.metric("Cached queries", len(pipeline.query_cache))

    st.divider()
    st.subheader("2. Ask a question")
    question = st.text_area("Enter a question about your uploaded documents", height=90,
                            placeholder="Example: Does AlphaTech have indirect exposure to sanctioned trade entities?")
    if st.button("Generate verified answer", disabled=not question.strip()):
        try:
            with st.spinner("Retrieving evidence, generating and verifying claims..."):
                result = pipeline.ask(question.strip())
            st.session_state.last_question = question.strip()
            st.session_state.last_result = result
        except Exception as exc:
            st.error(str(exc))

    if "last_result" in st.session_state:
        result = st.session_state.last_result
        st.subheader("3. Verified response")
        st.write(result["answer"])
        m1, m2, m3 = st.columns(3)
        m1.metric("Faithfulness", f"{result['faithfulness']:.2f}")
        m2.metric("Correction retries", result["retries"])
        m3.metric("Status", "Approved" if result["approved"] else "Fallback")

        with st.expander("Claim-level verification", expanded=True):
            if result["claims"]:
                st.dataframe(result["claims"], use_container_width=True)
            else:
                st.write("No verifiable claims were returned.")

        with st.expander("Retrieved text sources"):
            st.dataframe(result["text_sources"], use_container_width=True)

        with st.expander("Knowledge Graph evidence"):
            st.json(result["graph_triplets"])

        audit = pipeline.audit_log(st.session_state.last_question, result)
        st.download_button("Download JSON audit log", json.dumps(audit, indent=2, ensure_ascii=False),
                           file_name="graphrag_audit_log.json", mime="application/json")

    st.divider()
    st.subheader("4. Knowledge Graph")
    if pipeline.triplets:
        st.graphviz_chart(pipeline.graph.to_dot(), use_container_width=True)
    else:
        st.caption("Graph will appear after triplets have been extracted.")
else:
    st.warning("Initialize the pipeline and upload documents to begin.")
