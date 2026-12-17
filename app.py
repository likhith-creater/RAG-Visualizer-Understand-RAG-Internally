"""RAG Visualizer – Understand RAG Internally.

Don't just ask AI. See how AI thinks, searches and answers.
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from components.chunk_viewer import render_chunk_explorer
from components.embedding_viewer import render_embedding_and_vectordb_explorer
from components.pipeline_visualizer import render_learning_mode_controls, render_pipeline_overview
from components.search_results import (
    render_pipeline_logs_and_metrics,
    render_prompt_inspector,
    render_semantic_search_explorer,
)
from components.sidebar import SidebarConfig, render_sidebar
from rag.document_loader import load_pdf_document
from rag.embedding_engine import EmbeddingEngine
from rag.response_generator import generate_rag_response
from rag.retriever import build_rag_prompt, run_retrieval_pipeline
from rag.text_chunker import chunk_document_pages
from rag.vector_store import ChromaVectorStore
from utils.helpers import PipelineLogger, Timer, format_file_size, sanitize_collection_name
from utils.sample_pdf import ensure_sample_pdf

load_dotenv()

UPLOADS_DIR = Path("uploads")
CHROMA_DIR = Path("database/chroma_db")

st.set_page_config(
    page_title="RAG Visualizer – Understand RAG Internally",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Loading Sentence Transformer embedding model...")
def get_embedding_engine(model_name: str) -> EmbeddingEngine:
    """Cache the local SentenceTransformer model across Streamlit reruns."""
    return EmbeddingEngine(model_name=model_name)


@st.cache_resource
def get_vector_store(persist_dir: str) -> ChromaVectorStore:
    """Cache the persistent ChromaDB client across Streamlit reruns."""
    return ChromaVectorStore(persist_directory=persist_dir)


def _init_session_state() -> None:
    defaults = {
        "pipeline_logger": PipelineLogger(),
        "active_pdf_path": None,
        "active_pdf_name": None,
        "active_pdf_size": 0,
        "indexed_signature": None,
        "doc_result": None,
        "chunk_result": None,
        "embedding_result": None,
        "vectordb_snapshot": None,
        "collection_name": None,
        "indexing_step": 0,
        "pending_query": None,
        "retrieval_result": None,
        "generation_result": None,
        "query_step": 0,
        "chat_history": [],
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _reset_pipeline_state() -> None:
    st.session_state.pipeline_logger.clear()
    for key in (
        "active_pdf_path",
        "active_pdf_name",
        "indexed_signature",
        "doc_result",
        "chunk_result",
        "embedding_result",
        "vectordb_snapshot",
        "collection_name",
        "pending_query",
        "retrieval_result",
        "generation_result",
    ):
        st.session_state[key] = None
    st.session_state.active_pdf_size = 0
    st.session_state.indexing_step = 0
    st.session_state.query_step = 0
    st.session_state.chat_history = []


def _reset_query_state() -> None:
    st.session_state.pending_query = None
    st.session_state.retrieval_result = None
    st.session_state.generation_result = None
    st.session_state.query_step = 0
    st.session_state.chat_history = []


def _execute_indexing_stage(stage: int, config: SidebarConfig) -> None:
    """Execute a specific indexing stage (2..5) and record observability logs."""
    logger: PipelineLogger = st.session_state.pipeline_logger
    pdf_path: str | None = st.session_state.active_pdf_path
    if not pdf_path:
        return

    try:
        if stage == 2:
            logger.log("indexing", "Document Loading", "running", f"Extracting text from {st.session_state.active_pdf_name}...")
            doc_res = load_pdf_document(pdf_path)
            st.session_state.doc_result = doc_res
            st.session_state.chunk_result = None
            st.session_state.embedding_result = None
            st.session_state.vectordb_snapshot = None
            st.session_state.indexing_step = 2
            logger.log(
                "indexing",
                "Document Loading",
                "completed",
                f"Extracted {doc_res.total_characters:,} chars across {doc_res.page_count} page(s).",
                duration_ms=doc_res.load_time_ms,
            )

        elif stage == 3:
            doc_res = st.session_state.doc_result
            if doc_res is None:
                return
            chunk_res = chunk_document_pages(
                doc_result=doc_res,
                chunk_size=config.chunk_size,
                chunk_overlap=config.chunk_overlap,
            )
            st.session_state.chunk_result = chunk_res
            st.session_state.embedding_result = None
            st.session_state.vectordb_snapshot = None
            st.session_state.indexing_step = 3
            logger.log(
                "indexing",
                "Chunking",
                "completed",
                f"Created {chunk_res.total_chunks} chunks (size={config.chunk_size}, overlap={config.chunk_overlap}).",
                duration_ms=chunk_res.chunking_time_ms,
            )

        elif stage == 4:
            chunk_res = st.session_state.chunk_result
            if chunk_res is None:
                return
            engine = get_embedding_engine(config.embedding_model)
            emb_res = engine.embed_chunks(chunk_res.chunks)
            st.session_state.embedding_result = emb_res
            st.session_state.vectordb_snapshot = None
            st.session_state.indexing_step = 4
            logger.log(
                "indexing",
                "Embedding Generation",
                "completed",
                f"Generated {emb_res.total_vectors} vectors ({emb_res.dimensions}-D) via {emb_res.model_name}.",
                duration_ms=emb_res.embedding_time_ms,
            )

        elif stage == 5:
            chunk_res = st.session_state.chunk_result
            emb_res = st.session_state.embedding_result
            if chunk_res is None or emb_res is None:
                return
            store = get_vector_store(str(CHROMA_DIR))
            col_name = sanitize_collection_name(st.session_state.active_pdf_name or "document")
            snapshot = store.add_chunks(
                collection_name=col_name,
                chunks=chunk_res.chunks,
                embeddings=emb_res.vectors,
                reset=True,
            )
            st.session_state.collection_name = col_name
            st.session_state.vectordb_snapshot = snapshot
            st.session_state.indexing_step = 5
            st.session_state.indexed_signature = (
                st.session_state.active_pdf_name,
                st.session_state.active_pdf_size,
                config.chunk_size,
                config.chunk_overlap,
                config.embedding_model,
            )
            logger.log(
                "indexing",
                "Vector Database",
                "completed",
                f"Stored {snapshot.total_records} vectors in ChromaDB collection '{col_name}'.",
                duration_ms=snapshot.storage_time_ms,
            )
    except Exception as exc:
        logger.log("indexing", f"Stage {stage}", "error", str(exc))
        st.error(f"Indexing error at Stage {stage}: {exc}")


def _run_full_indexing(config: SidebarConfig) -> None:
    """Run Indexing Stages 2 -> 5 sequentially in Automatic Mode."""
    for stage in (2, 3, 4, 5):
        _execute_indexing_stage(stage, config)


def _execute_query_stage(stage: int, question: str, config: SidebarConfig) -> None:
    """Execute a specific Query Phase stage (6..9) and record observability logs."""
    logger: PipelineLogger = st.session_state.pipeline_logger
    col_name: str | None = st.session_state.collection_name
    if not col_name:
        st.warning("Please complete indexing (Stages 1-5) before asking a question.")
        return

    try:
        engine = get_embedding_engine(config.embedding_model)
        store = get_vector_store(str(CHROMA_DIR))

        if stage == 6:
            q_vec, q_stats, q_ms = engine.embed_query(question)
            from rag.retriever import RetrievalResult

            st.session_state.retrieval_result = RetrievalResult(
                query=question,
                collection_name=col_name,
                top_k=config.top_k,
                query_embedding=q_vec,
                query_vector_stats=q_stats,
                query_embedding_time_ms=q_ms,
            )
            st.session_state.generation_result = None
            st.session_state.query_step = 6
            logger.log(
                "query",
                "Query Embedding",
                "completed",
                f"Encoded question into {q_stats.dimensions}-D query vector.",
                duration_ms=q_ms,
            )

        elif stage == 7:
            ret = st.session_state.retrieval_result
            if ret is None:
                return
            with Timer() as timer:
                matches = store.query_similar(
                    collection_name=col_name,
                    query_embedding=ret.query_embedding,
                    top_k=config.top_k,
                )
            from rag.retriever import RetrievedChunk

            ret.retrieved_chunks = [
                RetrievedChunk(
                    rank=int(m["rank"]),
                    chunk_id=str(m["chunk_id"]),
                    content=str(m["content"]),
                    similarity_score=float(m["similarity_score"]),
                    distance=float(m["distance"]),
                    page_number=int(m["metadata"].get("page_number", 0)),
                    source_pdf=str(m["metadata"].get("source_pdf", st.session_state.active_pdf_name or "PDF")),
                    metadata=m["metadata"],
                )
                for m in matches
            ]
            ret.retrieval_time_ms = round(timer.elapsed_ms, 2)
            st.session_state.query_step = 7
            best = f"{ret.retrieved_chunks[0].similarity_score:.4f}" if ret.retrieved_chunks else "N/A"
            logger.log(
                "query",
                "Semantic Search",
                "completed",
                f"Retrieved {len(ret.retrieved_chunks)} chunk(s) from ChromaDB (best score: {best}).",
                duration_ms=ret.retrieval_time_ms,
            )

        elif stage == 8:
            ret = st.session_state.retrieval_result
            if ret is None:
                return
            from rag.retriever import DEFAULT_FINAL_INSTRUCTION, DEFAULT_SYSTEM_INSTRUCTION

            ctx, full_prompt = build_rag_prompt(question, ret.retrieved_chunks)
            ret.system_instruction = DEFAULT_SYSTEM_INSTRUCTION
            ret.context_block = ctx
            ret.final_instruction = DEFAULT_FINAL_INSTRUCTION
            ret.constructed_prompt = full_prompt
            st.session_state.query_step = 8
            logger.log(
                "query",
                "Context Injection",
                "completed",
                f"Constructed LLM prompt ({len(full_prompt):,} chars) with {len(ret.retrieved_chunks)} chunks.",
            )

        elif stage == 9:
            ret = st.session_state.retrieval_result
            if ret is None:
                return
            gen_res = generate_rag_response(
                retrieval_result=ret,
                provider=config.llm_provider,
                model_name=config.llm_model,
                api_key=config.api_key,
                temperature=config.temperature,
            )
            st.session_state.generation_result = gen_res
            st.session_state.query_step = 9

            if gen_res.error_message:
                logger.log("query", "LLM Generation", "error", gen_res.error_message, duration_ms=gen_res.generation_time_ms)
            else:
                logger.log(
                    "query",
                    "LLM Generation",
                    "completed",
                    f"Answer generated via {gen_res.model_name}.",
                    duration_ms=gen_res.generation_time_ms,
                )
                st.session_state.chat_history.append(
                    {
                        "question": question,
                        "answer": gen_res.answer,
                        "model": gen_res.model_name,
                        "provider": gen_res.provider,
                        "sources": gen_res.source_references,
                    }
                )
    except Exception as exc:
        logger.log("query", f"Stage {stage}", "error", str(exc))
        st.error(f"Query error at Stage {stage}: {exc}")


def _run_full_query(question: str, config: SidebarConfig) -> None:
    """Execute Query Stages 6 -> 9 automatically in Automatic Mode."""
    logger: PipelineLogger = st.session_state.pipeline_logger
    col_name = st.session_state.collection_name
    if not col_name:
        st.warning("Please upload and index a PDF first.")
        return

    engine = get_embedding_engine(config.embedding_model)
    store = get_vector_store(str(CHROMA_DIR))

    ret_res = run_retrieval_pipeline(
        query=question,
        collection_name=col_name,
        embedding_engine=engine,
        vector_store=store,
        top_k=config.top_k,
    )
    st.session_state.retrieval_result = ret_res
    logger.log(
        "query",
        "Query Embedding",
        "completed",
        f"Encoded question into {ret_res.query_vector_stats.dimensions}-D query vector.",
        duration_ms=ret_res.query_embedding_time_ms,
    )
    best = f"{ret_res.retrieved_chunks[0].similarity_score:.4f}" if ret_res.retrieved_chunks else "N/A"
    logger.log(
        "query",
        "Semantic Search",
        "completed",
        f"Retrieved {len(ret_res.retrieved_chunks)} chunks (top similarity: {best}).",
        duration_ms=ret_res.retrieval_time_ms,
    )
    logger.log(
        "query",
        "Context Injection",
        "completed",
        f"Constructed prompt ({len(ret_res.constructed_prompt):,} chars).",
    )

    gen_res = generate_rag_response(
        retrieval_result=ret_res,
        provider=config.llm_provider,
        model_name=config.llm_model,
        api_key=config.api_key,
        temperature=config.temperature,
    )
    st.session_state.generation_result = gen_res
    st.session_state.query_step = 9

    if gen_res.error_message:
        logger.log("query", "LLM Generation", "error", gen_res.error_message, duration_ms=gen_res.generation_time_ms)
    else:
        logger.log(
            "query",
            "LLM Generation",
            "completed",
            f"Answer generated via {gen_res.model_name}.",
            duration_ms=gen_res.generation_time_ms,
        )
        st.session_state.chat_history.append(
            {
                "question": question,
                "answer": gen_res.answer,
                "model": gen_res.model_name,
                "provider": gen_res.provider,
                "sources": gen_res.source_references,
            }
        )


def _register_uploaded_pdf(filename: str, raw_bytes: bytes, config: SidebarConfig) -> None:
    """Save uploaded PDF to uploads/ and trigger Stage 1 (+ auto-indexing if in Automatic Mode)."""
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    target = UPLOADS_DIR / filename
    target.write_bytes(raw_bytes)

    _reset_query_state()
    st.session_state.active_pdf_path = str(target)
    st.session_state.active_pdf_name = filename
    st.session_state.active_pdf_size = len(raw_bytes)
    st.session_state.doc_result = None
    st.session_state.chunk_result = None
    st.session_state.embedding_result = None
    st.session_state.vectordb_snapshot = None
    st.session_state.collection_name = None
    st.session_state.indexed_signature = None
    st.session_state.indexing_step = 1

    st.session_state.pipeline_logger.log(
        "indexing",
        "Document Upload",
        "completed",
        f"Uploaded {filename} ({format_file_size(len(raw_bytes))}).",
    )

    if config.execution_mode == "Automatic Mode":
        with st.spinner("Running RAG Indexing Pipeline (Load → Chunk → Embed → ChromaDB)..."):
            _run_full_indexing(config)
    else:
        # Run Stage 1 metadata peek? Wait until user clicks Next Step for Stage 2 in Learning Mode,
        # or load page count lightly; Stage 2 will perform full extraction.
        pass


def main() -> None:
    _init_session_state()
    config = render_sidebar()

    if config.reset_requested:
        _reset_pipeline_state()
        st.rerun()

    # Header Banner
    st.markdown(
        """
        <div style="padding:12px 18px;border-radius:12px;
        background:linear-gradient(90deg,#0f172a 0%,#1e3a8a 60%,#0f766e 100%);
        color:white;margin-bottom:16px;">
            <div style="font-size:1.55rem;font-weight:800;letter-spacing:-0.3px;">
                🧠 RAG Visualizer – Understand RAG Internally
            </div>
            <div style="font-size:0.95rem;color:#cbd5e1;margin-top:2px;">
                Don't just ask AI. See how AI thinks, searches and answers.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Handle Sample PDF Button
    if config.load_sample_requested:
        sample_path = ensure_sample_pdf(UPLOADS_DIR)
        _register_uploaded_pdf(sample_path.name, sample_path.read_bytes(), config)

    is_learning = config.execution_mode.startswith("Learning Mode")
    left_panel, right_panel = st.columns([1.0, 1.45], gap="large")

    # =========================================================================
    # LEFT PANEL — USER INTERFACE (Upload, PDF Info, Ask Questions, Answers)
    # =========================================================================
    with left_panel:
        st.markdown("## User Interface")

        uploaded_file = st.file_uploader(
            "Upload a PDF document",
            type=["pdf"],
            help="Upload any text-based PDF, or click 'Load Sample AI Notes PDF' in the sidebar.",
        )

        if uploaded_file is not None:
            file_bytes = uploaded_file.getvalue()
            if (
                st.session_state.active_pdf_name != uploaded_file.name
                or st.session_state.active_pdf_size != len(file_bytes)
            ):
                _register_uploaded_pdf(uploaded_file.name, file_bytes, config)

        # Detect parameter changes after a document was already indexed
        current_sig = (
            st.session_state.active_pdf_name,
            st.session_state.active_pdf_size,
            config.chunk_size,
            config.chunk_overlap,
            config.embedding_model,
        )
        if (
            st.session_state.active_pdf_path is not None
            and st.session_state.indexed_signature is not None
            and st.session_state.indexed_signature != current_sig
        ):
            st.warning("Chunking or embedding settings changed.")
            if st.button("Re-Index PDF with Updated Settings", type="primary", use_container_width=True):
                _reset_query_state()
                if is_learning:
                    st.session_state.indexing_step = 1
                    _execute_indexing_stage(2, config)
                else:
                    with st.spinner("Re-indexing PDF..."):
                        _run_full_indexing(config)
                st.rerun()

        # PDF Information Card
        if st.session_state.active_pdf_name:
            doc_res = st.session_state.doc_result
            pages_display = str(doc_res.page_count) if doc_res else "Pending Stage 2"
            idx_status = (
                "Indexed in ChromaDB ✓"
                if st.session_state.indexing_step >= 5
                else f"In Progress (Stage {st.session_state.indexing_step}/5)"
            )
            st.markdown("#### PDF Information")
            i1, i2 = st.columns(2)
            i1.metric("Filename", st.session_state.active_pdf_name)
            i2.metric("File Size", format_file_size(st.session_state.active_pdf_size))
            i3, i4 = st.columns(2)
            i3.metric("Pages", pages_display)
            i4.metric("Pipeline Status", idx_status)
        else:
            st.info("Upload a PDF above or click **Load Sample AI Notes PDF** in the sidebar to begin.")

        st.divider()

        # Question Answering Interface
        st.markdown("#### Ask Questions")
        can_query = st.session_state.indexing_step >= 5 and st.session_state.collection_name is not None

        if not can_query and st.session_state.active_pdf_name and is_learning:
            st.caption("Complete Indexing Stages 1–5 on the right panel using **Next Step →** to unlock Q&A.")

        # Quick suggested prompts
        q_sugg_1, q_sugg_2 = st.columns(2)
        suggested_q = None
        if q_sugg_1.button(
            "What is Artificial Intelligence?",
            disabled=not can_query,
            use_container_width=True,
        ):
            suggested_q = "What is Artificial Intelligence?"
        if q_sugg_2.button(
            "How does RAG reduce hallucinations?",
            disabled=not can_query,
            use_container_width=True,
        ):
            suggested_q = "How does RAG reduce hallucinations?"

        with st.form("ask_question_form", clear_on_submit=False):
            user_question = st.text_input(
                "Enter your question",
                placeholder="e.g., What is Artificial Intelligence?",
                disabled=not can_query,
            )
            ask_submitted = st.form_submit_button(
                "Ask & Trace Pipeline",
                type="primary",
                disabled=not can_query,
                use_container_width=True,
            )

        active_question = suggested_q or (user_question.strip() if ask_submitted and user_question.strip() else None)
        if active_question:
            st.session_state.pending_query = active_question
            if is_learning:
                _execute_query_stage(6, active_question, config)
            else:
                with st.spinner("Tracing Query Embedding → ChromaDB Search → Context Injection → LLM..."):
                    _run_full_query(active_question, config)

        # Latest Generation Error (if any)
        gen_res = st.session_state.generation_result
        if gen_res is not None and gen_res.error_message:
            st.error(f"**LLM Error ({gen_res.provider}):** {gen_res.error_message}")

        # Chat History & Source References
        st.divider()
        st.markdown("#### Chat History & Source References")
        if not st.session_state.chat_history:
            st.caption("Your Q&A history and grounded source citations will appear here.")
        else:
            for idx, turn in enumerate(reversed(st.session_state.chat_history), start=1):
                with st.container(border=True):
                    st.markdown(f"**Q:** {turn['question']}")
                    st.markdown(f"**A:** {turn['answer']}")
                    st.caption(f"Model: `{turn['model']}` ({turn['provider']})")
                    if turn["sources"]:
                        with st.expander(f"Source References ({len(turn['sources'])})", expanded=(idx == 1)):
                            for ref in turn["sources"]:
                                st.markdown(
                                    f"- **{ref.chunk_id}** | `{ref.source_pdf}` | "
                                    f"Page **{ref.page_number}** | Similarity: `{ref.similarity_score:.4f}`  \n"
                                    f"  _{ref.excerpt}_"
                                )

    # =========================================================================
    # RIGHT PANEL — LIVE RAG PIPELINE VISUALIZATION
    # =========================================================================
    with right_panel:
        st.markdown("## Live RAG Pipeline Visualization")

        # Learning Mode Step-by-Step Controls
        if is_learning and st.session_state.active_pdf_name is not None:
            if st.session_state.indexing_step < 5:
                prev_i, next_i = render_learning_mode_controls(
                    phase="Indexing",
                    current_step=max(1, st.session_state.indexing_step),
                    min_step=1,
                    max_step=5,
                    on_prev_key="learn_idx_prev",
                    on_next_key="learn_idx_next",
                )
                if prev_i and st.session_state.indexing_step > 1:
                    st.session_state.indexing_step -= 1
                    st.rerun()
                if next_i and st.session_state.indexing_step < 5:
                    _execute_indexing_stage(st.session_state.indexing_step + 1, config)
                    st.rerun()
            elif st.session_state.pending_query is not None and st.session_state.query_step >= 6:
                prev_q, next_q = render_learning_mode_controls(
                    phase="Query",
                    current_step=st.session_state.query_step,
                    min_step=6,
                    max_step=9,
                    on_prev_key="learn_qry_prev",
                    on_next_key="learn_qry_next",
                )
                if prev_q and st.session_state.query_step > 6:
                    st.session_state.query_step -= 1
                    st.rerun()
                if next_q and st.session_state.query_step < 9:
                    _execute_query_stage(
                        st.session_state.query_step + 1,
                        st.session_state.pending_query,
                        config,
                    )
                    st.rerun()
            else:
                st.success(
                    "Indexing Stages 1–5 completed in Learning Mode! "
                    "Now ask a question on the left panel to step through Stages 6–9."
                )

        idx_limit = st.session_state.indexing_step if is_learning else 5
        qry_limit = st.session_state.query_step if is_learning else 9

        tabs = st.tabs(
            [
                "Live Pipeline",
                "Text & Chunks",
                "Embeddings & Vector DB",
                "Semantic Search",
                "Prompt Inspector",
                "Logs & Metrics",
            ]
        )

        with tabs[0]:
            render_pipeline_overview(
                doc_result=st.session_state.doc_result,
                chunk_result=st.session_state.chunk_result,
                embedding_result=st.session_state.embedding_result,
                vectordb_snapshot=st.session_state.vectordb_snapshot,
                retrieval_result=st.session_state.retrieval_result,
                generation_result=st.session_state.generation_result,
                indexing_step_limit=idx_limit,
                query_step_limit=qry_limit,
            )

        with tabs[1]:
            render_chunk_explorer(
                doc_result=st.session_state.doc_result,
                chunk_result=st.session_state.chunk_result,
                indexing_step_limit=idx_limit,
            )

        with tabs[2]:
            render_embedding_and_vectordb_explorer(
                chunk_result=st.session_state.chunk_result,
                embedding_result=st.session_state.embedding_result,
                vectordb_snapshot=st.session_state.vectordb_snapshot,
                retrieval_result=st.session_state.retrieval_result,
                indexing_step_limit=idx_limit,
            )

        with tabs[3]:
            render_semantic_search_explorer(
                retrieval_result=st.session_state.retrieval_result,
                generation_result=st.session_state.generation_result,
                query_step_limit=qry_limit,
            )

        with tabs[4]:
            render_prompt_inspector(
                retrieval_result=st.session_state.retrieval_result,
                query_step_limit=qry_limit,
            )

        with tabs[5]:
            render_pipeline_logs_and_metrics(
                logger=st.session_state.pipeline_logger,
                doc_result=st.session_state.doc_result,
                chunk_result=st.session_state.chunk_result,
                embedding_result=st.session_state.embedding_result,
                vectordb_snapshot=st.session_state.vectordb_snapshot,
                retrieval_result=st.session_state.retrieval_result,
                generation_result=st.session_state.generation_result,
            )


if __name__ == "__main__":
    main()
