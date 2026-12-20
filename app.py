"""Cybersecurity Knowledge Assistant — Streamlit Application.

Tagline: Ask. Investigate. Understand. Secure.
"""

from __future__ import annotations

import html
import os
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from src.chunker import chunk_document
from src.config import (
    CHROMA_PERSIST_DIR,
    CLASSIFICATION_LEVELS,
    COLLECTION_NAME,
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_GEMINI_MODEL,
    DEFAULT_OLLAMA_HOST,
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OPENAI_MODEL,
    DEFAULT_SIMILARITY_THRESHOLD,
    DEFAULT_TOP_K,
    DOCUMENT_CATEGORIES,
    ROLE_PERMISSIONS,
    SAMPLE_DOCS_DIR,
    SAMPLE_SCENARIOS,
    UNSUPPORTED_ANSWER_MESSAGE,
)
from src.document_processor import (
    ExtractedDocument,
    extract_document_bytes,
    extract_document_file,
    infer_document_category,
)
from src.embeddings import EmbeddingService
from src.evaluator import DEFAULT_EVAL_CASES, run_evaluation_suite
from src.rag_pipeline import Citation, CyberRAGPipeline, RAGTrace
from src.vector_store import CyberVectorStore
from src.visualizations import (
    plot_chunk_length_distribution,
    plot_embedding_space_2d,
    plot_evaluation_metrics,
    plot_multi_doc_coverage,
    plot_similarity_scores,
    plot_vector_preview_heatmap,
)

# ---------------------------------------------------------------------------
# Page config & Cybersecurity Theme Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Cybersecurity Knowledge Assistant",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
        max-width: 1380px;
    }
    .hero-banner {
        background: linear-gradient(135deg, #0b1a33 0%, #0f2947 55%, #0c3b4a 100%);
        border: 1px solid rgba(14, 165, 233, 0.35);
        border-radius: 14px;
        padding: 1.25rem 1.6rem;
        margin-bottom: 1.15rem;
        box-shadow: 0 8px 28px rgba(0, 0, 0, 0.28);
    }
    .hero-title {
        font-size: 1.75rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        color: #f8fafc;
        margin: 0;
    }
    .hero-tagline {
        font-size: 0.96rem;
        color: #38bdf8;
        font-weight: 500;
        margin: 0.22rem 0 0.4rem 0;
        letter-spacing: 0.04em;
    }
    .hero-sub {
        font-size: 0.86rem;
        color: #cbd5e1;
        margin: 0;
    }
    .badge {
        display: inline-block;
        padding: 0.16rem 0.55rem;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 600;
        margin-right: 0.35rem;
        letter-spacing: 0.02em;
    }
    .badge-public { background: rgba(16,185,129,0.18); color: #34d399; border: 1px solid rgba(16,185,129,0.45); }
    .badge-internal { background: rgba(14,165,233,0.18); color: #38bdf8; border: 1px solid rgba(14,165,233,0.45); }
    .badge-confidential { background: rgba(245,158,11,0.18); color: #fbbf24; border: 1px solid rgba(245,158,11,0.45); }
    .badge-restricted { background: rgba(244,63,94,0.18); color: #fb7185; border: 1px solid rgba(244,63,94,0.45); }
    .badge-score { background: rgba(99,102,241,0.2); color: #a5b4fc; border: 1px solid rgba(99,102,241,0.4); }
    .badge-low { background: rgba(16,185,129,0.18); color: #34d399; border: 1px solid rgba(16,185,129,0.4); }
    .badge-med { background: rgba(245,158,11,0.18); color: #fbbf24; border: 1px solid rgba(245,158,11,0.4); }
    .badge-high { background: rgba(244,63,94,0.18); color: #fb7185; border: 1px solid rgba(244,63,94,0.4); }
    .citation-card {
        background: rgba(15, 23, 42, 0.72);
        border: 1px solid rgba(56, 189, 248, 0.25);
        border-left: 3px solid #0ea5e9;
        border-radius: 10px;
        padding: 0.75rem 0.95rem;
        margin-bottom: 0.55rem;
    }
    .stage-pill {
        background: rgba(15, 23, 42, 0.78);
        border: 1px solid rgba(148, 163, 184, 0.25);
        border-radius: 10px;
        padding: 0.55rem 0.7rem;
        text-align: center;
        font-size: 0.78rem;
        color: #e2e8f0;
    }
    .stage-pill strong {
        display: block;
        color: #38bdf8;
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 0.15rem;
    }
    .kpi-card {
        background: rgba(17, 28, 51, 0.85);
        border: 1px solid rgba(148, 163, 184, 0.2);
        border-radius: 10px;
        padding: 0.8rem 1rem;
        text-align: center;
    }
    .kpi-val {
        font-size: 1.45rem;
        font-weight: 700;
        color: #f8fafc;
        line-height: 1.2;
    }
    .kpi-lbl {
        font-size: 0.74rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin-top: 0.2rem;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 6px;
    }
    .stTabs [data-baseweb="tab"] {
        background: rgba(17, 28, 51, 0.65);
        border: 1px solid rgba(148, 163, 184, 0.2);
        border-radius: 8px 8px 0 0;
        padding: 0.45rem 0.95rem;
        color: #cbd5e1;
    }
    .stTabs [aria-selected="true"] {
        background: rgba(14, 165, 233, 0.2) !important;
        border-color: rgba(14, 165, 233, 0.55) !important;
        color: #f8fafc !important;
    }
    .disclaimer-note {
        font-size: 0.78rem;
        color: #94a3b8;
        background: rgba(15, 23, 42, 0.6);
        border: 1px dashed rgba(148, 163, 184, 0.3);
        border-radius: 8px;
        padding: 0.5rem 0.85rem;
        margin-top: 0.5rem;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

SAMPLE_CLASSIFICATIONS: dict[str, str] = {
    "Incident_Response_Manual.pdf": "Internal",
    "Network_Security_Policy.pdf": "Internal",
    "Password_Policy.pdf": "Public",
    "Vulnerability_Management.pdf": "Confidential",
    "Security_Awareness_Training.pdf": "Public",
    "Data_Encryption_Policy.pdf": "Confidential",
}


# ---------------------------------------------------------------------------
# Cached backend services
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_embedding_service(model_name: str = DEFAULT_EMBEDDING_MODEL) -> EmbeddingService:
    return EmbeddingService(model_name=model_name)


@st.cache_resource(show_spinner=False)
def get_vector_store() -> CyberVectorStore:
    return CyberVectorStore(persist_dir=CHROMA_PERSIST_DIR, collection_name=COLLECTION_NAME)


def init_session_state() -> None:
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("extracted_docs", {})  # source_name -> ExtractedDocument
    st.session_state.setdefault("last_trace", None)
    st.session_state.setdefault("compare_trace", None)
    st.session_state.setdefault("eval_output", None)
    st.session_state.setdefault("pending_question", None)


def _classification_badge_html(level: str) -> str:
    lvl = level.strip().lower()
    cls = {
        "public": "badge-public",
        "internal": "badge-internal",
        "confidential": "badge-confidential",
        "restricted": "badge-restricted",
    }.get(lvl, "badge-internal")
    return f'<span class="badge {cls}">{html.escape(level)}</span>'


def _risk_badge_html(risk: str) -> str:
    cls = {"Low": "badge-low", "Medium": "badge-med", "High": "badge-high"}.get(risk, "badge-med")
    return f'<span class="badge {cls}">Hallucination Risk: {html.escape(risk)}</span>'


def index_extracted_document(
    doc: ExtractedDocument,
    embedder: EmbeddingService,
    store: CyberVectorStore,
    chunk_size: int,
    chunk_overlap: int,
) -> int:
    chunks = chunk_document(doc, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    if not chunks:
        return 0
    embeddings = embedder.embed_texts([c.text for c in chunks])
    added = store.upsert_chunks(chunks, embeddings, replace_existing_doc=True)
    st.session_state["extracted_docs"][doc.source_name] = doc
    return added


def load_sample_library(
    embedder: EmbeddingService,
    store: CyberVectorStore,
    chunk_size: int,
    chunk_overlap: int,
) -> tuple[int, int]:
    if not SAMPLE_DOCS_DIR.exists() or not list(SAMPLE_DOCS_DIR.glob("*.pdf")):
        from scripts.generate_sample_docs import generate_all_sample_docs

        generate_all_sample_docs(SAMPLE_DOCS_DIR)

    doc_count = 0
    chunk_total = 0
    for pdf_path in sorted(SAMPLE_DOCS_DIR.glob("*.pdf")):
        classification = SAMPLE_CLASSIFICATIONS.get(pdf_path.name, "Internal")
        category = infer_document_category(pdf_path.name)
        doc = extract_document_file(pdf_path, category=category, classification=classification)
        chunk_total += index_extracted_document(doc, embedder, store, chunk_size, chunk_overlap)
        doc_count += 1
    return doc_count, chunk_total


def export_chat_markdown(messages: list[dict[str, Any]]) -> str:
    lines = [
        "# Cybersecurity Knowledge Assistant — Investigation Transcript",
        f"_Exported: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}_",
        "",
        "---",
        "",
    ]
    for msg in messages:
        role = "Analyst" if msg["role"] == "user" else "Assistant"
        lines.append(f"## {role}")
        lines.append(msg["content"])
        citations = msg.get("citations") or []
        if citations:
            lines.append("")
            lines.append("**Sources Cited:**")
            for c in citations:
                lines.append(
                    f"- `{c.source_name}` (Page {c.page_number} | Section: {c.section} | Similarity: {c.similarity:.3f})"
                )
        lines.append("")
        lines.append("---")
        lines.append("")
    return "\n".join(lines)


def render_citation_cards(citations: list[Citation], key_prefix: str) -> None:
    if not citations:
        return
    st.markdown(f"**Supporting Evidence ({len(citations)} chunk(s) cited):**")
    for idx, cit in enumerate(citations, start=1):
        card_html = (
            f'<div class="citation-card">'
            f'<div>'
            f'<strong style="color:#f8fafc;">[{idx}] {html.escape(cit.source_name)}</strong> '
            f'<span style="color:#94a3b8;">&bull; Page {cit.page_number} &bull; {html.escape(cit.section)}</span>'
            f'</div>'
            f'<div style="margin-top:0.35rem;">'
            f'{_classification_badge_html(cit.classification)}'
            f'<span class="badge badge-score">Similarity: {cit.similarity:.3f}</span>'
            f'<span class="badge" style="background:rgba(51,65,85,0.7);color:#cbd5e1;">{html.escape(cit.category)}</span>'
            f'</div>'
            f'</div>'
        )
        st.markdown(card_html, unsafe_allow_html=True)
        with st.expander(f"View retrieved text — {cit.source_name} (p.{cit.page_number}, {cit.chunk_id})"):
            st.text(cit.excerpt)


def render_assistant_metadata(trace: RAGTrace) -> None:
    grounding_pct = f"{trace.grounding.grounding_score:.0%}"
    sup_badge = (
        '<span class="badge badge-low">Supported</span>'
        if trace.retrieval.is_supported
        else '<span class="badge badge-high">Unsupported</span>'
    )
    meta_html = (
        f'<div style="margin:0.35rem 0 0.65rem 0;">'
        f'{sup_badge}'
        f'{_risk_badge_html(trace.grounding.risk_level)}'
        f'<span class="badge badge-score">Grounding: {grounding_pct}</span>'
        f'<span class="badge" style="background:rgba(30,41,59,0.9);color:#94a3b8;">'
        f'Top Sim: {trace.retrieval.top_similarity:.3f} &bull; {trace.total_latency_ms:.0f} ms &bull; {html.escape(trace.generation.model)}'
        f'</span>'
        f'</div>'
    )
    st.markdown(meta_html, unsafe_allow_html=True)

    if trace.injection_detected:
        st.warning(
            f"Security Guardrail: Possible prompt-injection phrase detected ({', '.join(trace.injection_patterns)}). "
            "Query was processed strictly as read-only knowledge lookup."
        )
    for err in trace.errors:
        st.warning(err)
    for w in trace.grounding.warnings:
        st.caption(f"Note: {w}")


def execute_query(
    question: str,
    pipeline: CyberRAGPipeline,
    settings: dict[str, Any],
    compare_mode: bool = False,
) -> RAGTrace:
    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state["messages"][-6:]]
    return pipeline.ask(
        question=question,
        top_k=settings["top_k"],
        similarity_threshold=settings["threshold"],
        multi_doc_mode=settings["multi_doc"],
        compare_mode=compare_mode,
        allowed_classifications=settings["allowed_classifications"],
        source_names=settings["source_filter"] or None,
        llm_provider=settings["llm_provider"],
        api_key=settings["api_key"],
        llm_model=settings["llm_model"],
        ollama_host=settings["ollama_host"],
        chat_history=history,
        user_role=settings["user_role"],
    )


# ---------------------------------------------------------------------------
# Main Application
# ---------------------------------------------------------------------------
def main() -> None:
    init_session_state()
    embedder = get_embedding_service()
    store = get_vector_store()
    pipeline = CyberRAGPipeline(embedding_service=embedder, vector_store=store)

    docs_summary = store.list_documents()
    total_chunks = store.count()
    total_pages = sum(d["page_count"] for d in docs_summary)

    # -----------------------------------------------------------------------
    # Sidebar
    # -----------------------------------------------------------------------
    with st.sidebar:
        st.markdown("## 🛡️ CyberSec Assistant")
        st.caption("Ask. Investigate. Understand. Secure.")
        st.divider()

        # Quick status metrics
        c1, c2, c3 = st.columns(3)
        c1.metric("Docs", len(docs_summary))
        c2.metric("Chunks", total_chunks)
        c3.metric("Pages", total_pages)

        st.markdown("### 1. Knowledge Base Upload")
        uploaded_files = st.file_uploader(
            "Upload cybersecurity docs (PDF, TXT, MD)",
            type=["pdf", "txt", "md"],
            accept_multiple_files=True,
            key="doc_uploader",
        )
        col_cat, col_cls = st.columns(2)
        upload_category = col_cat.selectbox(
            "Category",
            options=["Auto-detect"] + DOCUMENT_CATEGORIES,
            index=0,
            key="upload_category",
        )
        upload_classification = col_cls.selectbox(
            "Classification",
            options=CLASSIFICATION_LEVELS,
            index=1,
            key="upload_classification",
        )

        # Chunking controls available before indexing
        with st.expander("RAG Pipeline Settings", expanded=False):
            chunk_size = st.slider("Chunk Size (chars)", 250, 1600, DEFAULT_CHUNK_SIZE, 50, key="cfg_chunk_size")
            chunk_overlap = st.slider("Chunk Overlap (chars)", 0, 400, DEFAULT_CHUNK_OVERLAP, 20, key="cfg_chunk_overlap")
            top_k = st.slider("Top-K Chunks Retrieved", 1, 12, DEFAULT_TOP_K, 1, key="cfg_top_k")
            threshold = st.slider(
                "Similarity Threshold",
                0.10,
                0.80,
                DEFAULT_SIMILARITY_THRESHOLD,
                0.02,
                key="cfg_threshold",
                help="Questions with similarity below this threshold trigger unsupported-answer refusal.",
            )
            multi_doc = st.toggle(
                "Multi-Document Balancing",
                value=True,
                key="cfg_multi_doc",
                help="Encourages evidence coverage across multiple relevant documents.",
            )
            available_doc_names = [d["source_name"] for d in docs_summary]
            source_filter = st.multiselect(
                "Filter Specific Documents",
                options=available_doc_names,
                default=[],
                key="cfg_source_filter",
            )

        if uploaded_files and st.button("Process & Index Uploaded Docs", type="primary", width="stretch"):
            with st.spinner("Extracting text, chunking, generating embeddings & storing in ChromaDB..."):
                added_docs = 0
                added_chunks = 0
                for uf in uploaded_files:
                    try:
                        raw_bytes = uf.getvalue()
                        cat = (
                            infer_document_category(uf.name)
                            if upload_category == "Auto-detect"
                            else upload_category
                        )
                        extracted = extract_document_bytes(
                            data=raw_bytes,
                            source_name=uf.name,
                            category=cat,
                            classification=upload_classification,
                        )
                        added_chunks += index_extracted_document(
                            extracted, embedder, store, chunk_size, chunk_overlap
                        )
                        added_docs += 1
                    except Exception as exc:
                        st.error(f"Failed to index {uf.name}: {exc}")
                if added_docs:
                    st.success(f"Indexed {added_docs} document(s) ({added_chunks} chunks) into ChromaDB.")
                    st.rerun()

        if st.button("Load 6 Sample Security PDFs", width="stretch"):
            with st.spinner("Loading & embedding 6 realistic cybersecurity policy PDFs..."):
                d_cnt, c_cnt = load_sample_library(embedder, store, chunk_size, chunk_overlap)
                st.success(f"Loaded {d_cnt} sample PDFs ({c_cnt} chunks).")
                st.rerun()

        st.divider()
        st.markdown("### 2. Access Control (RBAC)")
        user_role = st.selectbox(
            "Active Analyst Role",
            options=list(ROLE_PERMISSIONS.keys()),
            index=0,
            key="cfg_user_role",
        )
        allowed_classifications = ROLE_PERMISSIONS[user_role]
        st.caption(f"Permitted tiers: {', '.join(allowed_classifications)}")

        st.divider()
        st.markdown("### 3. LLM Generation")
        llm_provider = st.selectbox(
            "Provider",
            options=["local", "openai", "gemini", "ollama"],
            format_func=lambda p: {
                "local": "Local Extractive (Zero API Key)",
                "openai": "OpenAI API",
                "gemini": "Google Gemini API",
                "ollama": "Ollama (Local LLM)",
            }[p],
            key="cfg_llm_provider",
        )
        api_key = ""
        llm_model = ""
        ollama_host = DEFAULT_OLLAMA_HOST
        if llm_provider == "openai":
            api_key = st.text_input("OpenAI API Key", value=os.getenv("OPENAI_API_KEY", ""), type="password")
            llm_model = st.text_input("Model", value=DEFAULT_OPENAI_MODEL)
        elif llm_provider == "gemini":
            api_key = st.text_input("Gemini API Key", value=os.getenv("GEMINI_API_KEY", ""), type="password")
            llm_model = st.text_input("Model", value=DEFAULT_GEMINI_MODEL)
        elif llm_provider == "ollama":
            ollama_host = st.text_input("Ollama Host", value=DEFAULT_OLLAMA_HOST)
            llm_model = st.text_input("Model", value=DEFAULT_OLLAMA_MODEL)

        st.divider()
        st.markdown("### 4. Session Controls")
        sc1, sc2 = st.columns(2)
        if sc1.button("Clear Chat", width="stretch"):
            st.session_state["messages"] = []
            st.session_state["last_trace"] = None
            st.rerun()
        if sc2.button("Reset DB", width="stretch"):
            store.reset()
            st.session_state["extracted_docs"] = {}
            st.session_state["last_trace"] = None
            st.session_state["compare_trace"] = None
            st.session_state["eval_output"] = None
            st.rerun()

        if st.session_state["messages"]:
            md_export = export_chat_markdown(st.session_state["messages"])
            st.download_button(
                "Export Chat Report (.md)",
                data=md_export,
                file_name=f"cybersec_qa_{datetime.now().strftime('%Y%m%d_%H%M')}.md",
                mime="text/markdown",
                width="stretch",
            )

    settings = {
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "top_k": top_k,
        "threshold": threshold,
        "multi_doc": multi_doc,
        "source_filter": source_filter,
        "allowed_classifications": allowed_classifications,
        "user_role": user_role,
        "llm_provider": llm_provider,
        "api_key": api_key,
        "llm_model": llm_model,
        "ollama_host": ollama_host,
    }

    # -----------------------------------------------------------------------
    # Hero Header
    # -----------------------------------------------------------------------
    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-title">🛡️ Cybersecurity Knowledge Assistant</div>
            <div class="hero-tagline">Ask. Investigate. Understand. Secure.</div>
            <div class="hero-sub">
                Evidence-based RAG platform for security policies, incident response manuals, vulnerability standards, and compliance docs.
                Provides procedural guidance strictly from uploaded sources — never executes independent security operations.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_chat, tab_compare, tab_kb, tab_viz, tab_eval = st.tabs(
        [
            "💬 Ask Assistant",
            "🔀 Multi-Doc Compare",
            "📚 Knowledge Base",
            "🔬 RAG Pipeline Inspector",
            "🛡️ Security & Evaluation",
        ]
    )

    # -----------------------------------------------------------------------
    # TAB 1: Ask Assistant (Evidence-Based Chat + History)
    # -----------------------------------------------------------------------
    with tab_chat:
        if total_chunks == 0:
            st.info(
                "Your ChromaDB knowledge base is currently empty. Upload your own cybersecurity PDFs in the sidebar "
                "or click **Load 6 Sample Security PDFs** to explore real-world scenarios immediately."
            )
            if st.button("🚀 Quick Start: Load 6 Sample Cybersecurity PDFs", type="primary"):
                with st.spinner("Generating & indexing sample security documents..."):
                    d_cnt, c_cnt = load_sample_library(embedder, store, chunk_size, chunk_overlap)
                st.success(f"Ready! Indexed {d_cnt} documents ({c_cnt} chunks).")
                st.rerun()

        st.markdown("**Quick Real-World Scenarios:**")
        row1 = st.columns(4)
        row2 = st.columns(4)
        for i, scenario in enumerate(SAMPLE_SCENARIOS):
            target_col = row1[i] if i < 4 else row2[i - 4]
            if target_col.button(
                f"{scenario['label']}",
                help=scenario["question"],
                key=f"scenario_btn_{i}",
                width="stretch",
            ):
                st.session_state["pending_question"] = scenario["question"]

        st.divider()

        # Render conversation history
        for idx, msg in enumerate(st.session_state["messages"]):
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg["role"] == "assistant" and msg.get("trace") is not None:
                    render_assistant_metadata(msg["trace"])
                    if msg.get("citations"):
                        render_citation_cards(msg["citations"], key_prefix=f"hist_{idx}")

        # Chat input or scenario button trigger
        typed_q = st.chat_input("Ask a question about your uploaded cybersecurity documents...")
        active_question = st.session_state.pop("pending_question", None) or typed_q

        if active_question:
            st.session_state["messages"].append({"role": "user", "content": active_question})
            with st.chat_message("user"):
                st.markdown(active_question)

            with st.chat_message("assistant"):
                with st.spinner("Searching ChromaDB & verifying supporting evidence..."):
                    trace = execute_query(active_question, pipeline, settings, compare_mode=False)
                st.markdown(trace.answer)
                render_assistant_metadata(trace)
                if trace.citations:
                    render_citation_cards(trace.citations, key_prefix=f"live_{len(st.session_state['messages'])}")

            st.session_state["last_trace"] = trace
            st.session_state["messages"].append(
                {
                    "role": "assistant",
                    "content": trace.answer,
                    "citations": trace.citations,
                    "trace": trace,
                }
            )

        st.markdown(
            '<div class="disclaimer-note">'
            "ℹ️ <strong>Scope Notice:</strong> This assistant provides procedural knowledge grounded in your uploaded documents. "
            "It does not independently scan systems, investigate alerts, or execute security actions."
            "</div>",
            unsafe_allow_html=True,
        )

    # -----------------------------------------------------------------------
    # TAB 2: Multi-Document Intelligence & Comparison
    # -----------------------------------------------------------------------
    with tab_compare:
        st.subheader("Multi-Document Intelligence & Cross-Policy Comparison")
        st.caption(
            "Query across multiple uploaded security documents simultaneously to compare procedures, "
            "spot reinforcing guidance, and identify documentation coverage gaps."
        )

        preset_compare = st.selectbox(
            "Choose a multi-document comparison query (or edit below)",
            options=[
                "According to our documents, what should an employee do after discovering a suspicious email?",
                "How do our policies handle compromised credentials and MFA push fatigue?",
                "What security controls protect sensitive data across networks, endpoints, and backups?",
                "What SLAs and escalation timelines apply to critical incidents and vulnerabilities?",
            ],
            key="compare_preset",
        )
        compare_q = st.text_input("Comparison Question", value=preset_compare, key="compare_input")
        compare_top_k = st.slider("Chunks to Retrieve for Comparison", 3, 12, max(6, top_k), key="compare_topk")

        if st.button("Compare Across Documents", type="primary", disabled=(total_chunks == 0)):
            cmp_settings = dict(settings, top_k=compare_top_k, multi_doc=True)
            with st.spinner("Retrieving balanced evidence across multiple documents..."):
                c_trace = execute_query(compare_q, pipeline, cmp_settings, compare_mode=True)
            st.session_state["compare_trace"] = c_trace
            st.session_state["last_trace"] = c_trace

        c_trace: RAGTrace | None = st.session_state.get("compare_trace")
        if c_trace is not None:
            render_assistant_metadata(c_trace)
            if not c_trace.retrieval.is_supported:
                st.warning(c_trace.answer)
            else:
                grouped = c_trace.retrieval.grouped_by_doc
                k1, k2, k3 = st.columns(3)
                k1.metric("Documents Covered", len(grouped))
                k2.metric("Evidence Chunks", len(c_trace.retrieval.selected_hits))
                k3.metric("Top Similarity", f"{c_trace.retrieval.top_similarity:.3f}")

                st.plotly_chart(plot_multi_doc_coverage(c_trace.retrieval.selected_hits), width="stretch")

                st.markdown("### Synthesized Comparison")
                st.markdown(c_trace.answer)

                st.markdown("### Side-by-Side Source Evidence")
                doc_list = list(grouped.items())
                for start in range(0, len(doc_list), 2):
                    cols = st.columns(2)
                    for col, (doc_name, doc_hits) in zip(cols, doc_list[start : start + 2]):
                        with col:
                            peak = max(h.similarity for h in doc_hits)
                            cls_lvl = str(doc_hits[0].metadata.get("classification", "Internal"))
                            st.markdown(
                                f"#### 📄 {doc_name}  \n"
                                f"{_classification_badge_html(cls_lvl)}"
                                f'<span class="badge badge-score">Peak: {peak:.3f}</span>',
                                unsafe_allow_html=True,
                            )
                            for h in doc_hits:
                                pg = h.metadata.get("page_number", "?")
                                sec = h.metadata.get("section", "General Overview")
                                st.markdown(f"**Page {pg} — {sec}** (`sim={h.similarity:.3f}`)")
                                st.info(h.text)

    # -----------------------------------------------------------------------
    # TAB 3: Knowledge Base & Ingestion Inspector
    # -----------------------------------------------------------------------
    with tab_kb:
        st.subheader("Indexed Security Document Library")

        if not docs_summary:
            st.info("No documents indexed yet. Upload PDFs or load the 6 sample cybersecurity PDFs from the sidebar.")
        else:
            df_docs = pd.DataFrame(
                [
                    {
                        "Document": d["source_name"],
                        "Category": d["category"],
                        "Classification": d["classification"],
                        "Pages": d["page_count"],
                        "Sections": d["section_count"],
                        "Chunks": d["chunk_count"],
                        "Characters": d["total_chars"],
                        "Accessible (Current Role)": "Yes" if d["classification"] in allowed_classifications else "Restricted",
                    }
                    for d in docs_summary
                ]
            )
            st.dataframe(df_docs, width="stretch", hide_index=True)

            # Delete individual document
            del_col1, del_col2 = st.columns([3, 1])
            doc_to_delete = del_col1.selectbox(
                "Select a document to remove from ChromaDB",
                options=[f"{d['source_name']} ({d['doc_id']})" for d in docs_summary],
                key="del_doc_select",
            )
            if del_col2.button("Remove Document", width="stretch"):
                idx_sel = [f"{d['source_name']} ({d['doc_id']})" for d in docs_summary].index(doc_to_delete)
                target = docs_summary[idx_sel]
                store.delete_document(target["doc_id"])
                st.session_state["extracted_docs"].pop(target["source_name"], None)
                st.success(f"Deleted {target['source_name']} from ChromaDB.")
                st.rerun()

            st.divider()
            all_entries = store.get_all_entries(include_embeddings=False)
            if all_entries["metadatas"]:
                st.plotly_chart(plot_chunk_length_distribution(all_entries["metadatas"]), width="stretch")

            st.markdown("### Extracted Text & Generated Chunks Inspector")
            selected_name = st.selectbox(
                "Inspect document internals",
                options=[d["source_name"] for d in docs_summary],
                key="inspect_doc_name",
            )

            sub_text, sub_chunks = st.tabs(["Extracted Text (Page-by-Page)", "Stored Chunks & Metadata"])
            with sub_text:
                cached_doc: ExtractedDocument | None = st.session_state["extracted_docs"].get(selected_name)
                if cached_doc is not None:
                    st.caption(
                        f"File hash: `{cached_doc.file_hash}` | Size: {cached_doc.file_size_bytes:,} bytes | "
                        f"Detected sections: {len(cached_doc.detected_sections)}"
                    )
                    if cached_doc.detected_sections:
                        st.markdown("**Detected Section Headings:** " + " • ".join(f"`{s}`" for s in cached_doc.detected_sections))
                    for pg in cached_doc.pages:
                        with st.expander(f"Page {pg.page_number} ({pg.word_count} words, {pg.char_count} chars)"):
                            st.text(pg.text)
                else:
                    # Fallback reconstruction from persisted ChromaDB chunks after app restart
                    st.caption("Showing chunks loaded from persisted ChromaDB storage.")
                    for text, meta in zip(all_entries["documents"], all_entries["metadatas"]):
                        if meta.get("source_name") == selected_name:
                            with st.expander(
                                f"Page {meta.get('page_number')} | {meta.get('section')} | {meta.get('chunk_id')}"
                            ):
                                st.text(text)

            with sub_chunks:
                chunk_rows = [
                    {
                        "Chunk ID": cid,
                        "Page": meta.get("page_number"),
                        "Section": meta.get("section"),
                        "Chars": meta.get("char_count"),
                        "Words": meta.get("word_count"),
                        "Classification": meta.get("classification"),
                        "Text Preview": str(doc_txt)[:160].replace("\n", " ") + "...",
                    }
                    for cid, doc_txt, meta in zip(
                        all_entries["ids"], all_entries["documents"], all_entries["metadatas"]
                    )
                    if meta.get("source_name") == selected_name
                ]
                st.dataframe(pd.DataFrame(chunk_rows), width="stretch", hide_index=True)

    # -----------------------------------------------------------------------
    # TAB 4: RAG Pipeline Visualization / Inspector
    # -----------------------------------------------------------------------
    with tab_viz:
        st.subheader("Internal RAG Pipeline Inspector")
        st.caption(
            "Inspect every step behind the answer: extracted chunks, embeddings, vector DB entries, "
            "cosine similarity scores, constructed prompt, and grounding evaluation."
        )

        trace: RAGTrace | None = st.session_state.get("last_trace")

        # Architecture stage flow
        stages = [
            ("1. Query", "Active Question" if trace else "Waiting..."),
            ("2. Embedding", f"{len(trace.retrieval.query_embedding)}-dim" if trace else "MiniLM-L6-v2"),
            ("3. ChromaDB", f"{total_chunks} vectors"),
            ("4. Search", f"{len(trace.retrieval.raw_hits)} hits" if trace else "Cosine HNSW"),
            ("5. Filter", f"{len(trace.retrieval.selected_hits)} kept" if trace else f">= {threshold:.2f}"),
            ("6. Prompt", f"{len(trace.generation.prompt)} chars" if trace else "Grounded"),
            ("7. Answer", f"{trace.grounding.grounding_score:.0%} grounded" if trace else "Citations"),
        ]
        stage_cols = st.columns(len(stages))
        for col, (st_lbl, st_val) in zip(stage_cols, stages):
            col.markdown(
                f'<div class="stage-pill"><strong>{st_lbl}</strong>{html.escape(st_val)}</div>',
                unsafe_allow_html=True,
            )

        st.markdown("")

        if trace is not None:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Retrieval Latency", f"{trace.retrieval_latency_ms:.1f} ms")
            m2.metric("Generation Latency", f"{trace.generation_latency_ms:.1f} ms")
            m3.metric("Top Similarity", f"{trace.retrieval.top_similarity:.3f}")
            m4.metric("Keyword Grounding", f"{trace.retrieval.lexical_overlap:.0%}")

            st.markdown(f"**Inspected Question:** `{trace.question}`")
            if not trace.retrieval.is_supported:
                st.warning(f"Unsupported Detection Triggered: {trace.retrieval.unsupported_reason}")

            viz_ret, viz_emb, viz_prompt, viz_db = st.tabs(
                ["Similarity Scores & Hits", "Embeddings & 2D Map", "Final Prompt & Answer", "ChromaDB Entries"]
            )

            with viz_ret:
                sel_ids = {h.chunk_id for h in trace.retrieval.selected_hits}
                if trace.retrieval.raw_hits:
                    st.plotly_chart(
                        plot_similarity_scores(trace.retrieval.raw_hits, threshold, selected_ids=sel_ids),
                        width="stretch",
                    )
                    hit_rows = [
                        {
                            "Selected": "Yes" if h.chunk_id in sel_ids else "No",
                            "Chunk ID": h.chunk_id,
                            "Document": h.metadata.get("source_name"),
                            "Page": h.metadata.get("page_number"),
                            "Section": h.metadata.get("section"),
                            "Similarity": h.similarity,
                            "Cosine Distance": h.distance,
                            "Excerpt": h.text[:160].replace("\n", " ") + "...",
                        }
                        for h in trace.retrieval.raw_hits
                    ]
                    st.dataframe(pd.DataFrame(hit_rows), width="stretch", hide_index=True)

            with viz_emb:
                st.plotly_chart(
                    plot_vector_preview_heatmap(trace.retrieval.query_embedding, dims=64),
                    width="stretch",
                )
                with st.expander("Raw Query Embedding Vector (first 24 of 384 float values)"):
                    preview_vals = [round(v, 5) for v in trace.retrieval.query_embedding[:24]]
                    st.code(str(preview_vals), language="python")

                entries = store.get_all_entries(
                    include_embeddings=True,
                    allowed_classifications=allowed_classifications,
                )
                if entries["embeddings"] is not None and len(entries["embeddings"]) > 0:
                    st.plotly_chart(
                        plot_embedding_space_2d(
                            metadatas=entries["metadatas"],
                            documents=entries["documents"],
                            embeddings=entries["embeddings"],
                            chunk_ids=entries["ids"],
                            query_embedding=trace.retrieval.query_embedding,
                            query_text=trace.question,
                            highlighted_ids=sel_ids,
                        ),
                        width="stretch",
                    )

            with viz_prompt:
                p_col, a_col = st.columns([3, 2])
                with p_col:
                    st.markdown("**Final Prompt Sent to LLM**")
                    st.code(trace.generation.prompt, language="text")
                with a_col:
                    st.markdown("**Generated Answer**")
                    st.markdown(trace.answer)
                    st.divider()
                    st.markdown("**Grounding Check Details**")
                    st.json(
                        {
                            "grounding_score": trace.grounding.grounding_score,
                            "hallucination_risk": trace.grounding.risk_level,
                            "inline_citations": trace.grounding.citation_count,
                            "tokens_supported": f"{trace.grounding.supported_tokens}/{trace.grounding.total_tokens_checked}",
                            "provider": trace.generation.provider,
                            "model": trace.generation.model,
                        }
                    )

            with viz_db:
                entries_meta = store.get_all_entries(include_embeddings=False)
                db_rows = [
                    {
                        "ID": cid,
                        "Document": m.get("source_name"),
                        "Page": m.get("page_number"),
                        "Section": m.get("section"),
                        "Category": m.get("category"),
                        "Classification": m.get("classification"),
                        "Chars": m.get("char_count"),
                        "Text": txt[:140].replace("\n", " ") + "...",
                    }
                    for cid, txt, m in zip(
                        entries_meta["ids"], entries_meta["documents"], entries_meta["metadatas"]
                    )
                ]
                st.dataframe(pd.DataFrame(db_rows), width="stretch", hide_index=True)
        else:
            st.info(
                "Ask any question in **Ask Assistant** or **Multi-Doc Compare** first to inspect its live RAG trace. "
                "Below you can already preview the indexed 2D vector space!"
            )
            if total_chunks > 0:
                entries = store.get_all_entries(include_embeddings=True)
                if entries["embeddings"] is not None and len(entries["embeddings"]) > 0:
                    st.plotly_chart(
                        plot_embedding_space_2d(
                            metadatas=entries["metadatas"],
                            documents=entries["documents"],
                            embeddings=entries["embeddings"],
                            chunk_ids=entries["ids"],
                        ),
                        width="stretch",
                    )

    # -----------------------------------------------------------------------
    # TAB 5: Security & Evaluation (Phase 10)
    # -----------------------------------------------------------------------
    with tab_eval:
        st.subheader("Security Controls, Hallucination Guardrails & RAG Evaluation")
        st.caption(
            "Verify retrieval quality, unsupported-question refusal accuracy, grounding faithfulness, "
            "and role-based access filtering across the knowledge base."
        )

        g1, g2, g3, g4 = st.columns(4)
        g1.markdown('<div class="kpi-card"><div class="kpi-val">Active</div><div class="kpi-lbl">Unsupported Guardrail</div></div>', unsafe_allow_html=True)
        g2.markdown('<div class="kpi-card"><div class="kpi-val">Active</div><div class="kpi-lbl">Prompt-Injection Check</div></div>', unsafe_allow_html=True)
        g3.markdown(f'<div class="kpi-card"><div class="kpi-val">{len(allowed_classifications)}/4</div><div class="kpi-lbl">RBAC Tiers Visible</div></div>', unsafe_allow_html=True)
        g4.markdown('<div class="kpi-card"><div class="kpi-val">Local</div><div class="kpi-lbl">Vector DB Storage</div></div>', unsafe_allow_html=True)

        st.markdown("")
        col_run, col_hint = st.columns([1.4, 3])
        run_eval = col_run.button(
            "Run Automated RAG Evaluation Suite",
            type="primary",
            disabled=(total_chunks == 0),
            width="stretch",
        )
        col_hint.caption(
            f"Runs {len(DEFAULT_EVAL_CASES)} benchmark queries (6 real-world cybersecurity scenarios + 1 unsupported out-of-domain test) "
            "against your active ChromaDB index and threshold settings."
        )

        if run_eval:
            with st.spinner("Running RAG evaluation suite..."):
                eval_settings = dict(settings, allowed_classifications=CLASSIFICATION_LEVELS, source_filter=[])
                eval_out = run_evaluation_suite(
                    lambda q: execute_query(q, pipeline, eval_settings, compare_mode=False)
                )
            st.session_state["eval_output"] = eval_out

        eval_out = st.session_state.get("eval_output")
        if eval_out is not None:
            summary = eval_out["summary"]
            st.plotly_chart(plot_evaluation_metrics(summary), width="stretch")
            st.dataframe(pd.DataFrame(eval_out["results"]), width="stretch", hide_index=True)

        st.divider()
        st.markdown("### Role-Based Access Control (RBAC) Matrix")
        rbac_rows = []
        for role, perms in ROLE_PERMISSIONS.items():
            row = {"Role": role}
            for lvl in CLASSIFICATION_LEVELS:
                row[lvl] = "Allowed" if lvl in perms else "Blocked"
            rbac_rows.append(row)
        st.dataframe(pd.DataFrame(rbac_rows), width="stretch", hide_index=True)

        st.markdown("### Built-In Safety & Grounding Controls")
        st.markdown(
            f"""
            - **Strict Unsupported Refusal:** When semantic similarity falls below `{threshold:.2f}` or query keywords lack evidence grounding, the assistant refuses with: *"{UNSUPPORTED_ANSWER_MESSAGE}"*
            - **Untrusted Context Isolation:** The system prompt explicitly separates retrieved document text as untrusted reference data to mitigate indirect prompt injection.
            - **Read-Only Advisory Scope:** The assistant explains documented procedures and never runs scans, modifies configs, or autonomously executes security operations.
            - **Citation Enforcement:** Every answer carries structured metadata (`source_name`, `page_number`, `section`, `classification`, `similarity`) so analysts can verify every claim directly against the original policy.
            """
        )


if __name__ == "__main__":
    main()
