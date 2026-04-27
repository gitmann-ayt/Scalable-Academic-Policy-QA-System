"""
Academic Policy QA System — Streamlit Web Interface
=====================================================
Run with: streamlit run main.py
"""

import os
import time
import json
import hashlib
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path
from dotenv import load_dotenv
import tempfile

load_dotenv()

from retrieval.pipeline import AcademicQAPipeline
from preprocessing.ingestion import ingest_pdf, simulate_larger_corpus
from evaluation.experiments import run_all_experiments
from utils.vector_store import ChromaPolicyStore


# ─── Page Config ──────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Academic Policy QA System",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'IBM Plex Sans', sans-serif;
    }

    .main-header {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        padding: 2rem 2.5rem;
        border-radius: 12px;
        margin-bottom: 2rem;
        border: 1px solid #e94560;
    }

    .main-header h1 {
        color: #ffffff;
        font-size: 2rem;
        font-weight: 700;
        margin: 0;
        letter-spacing: -0.5px;
    }

    .main-header p {
        color: #a0aec0;
        margin: 0.5rem 0 0 0;
        font-size: 0.95rem;
    }

    .badge {
        display: inline-block;
        background: #e94560;
        color: white;
        padding: 2px 10px;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 600;
        margin-right: 6px;
        letter-spacing: 0.5px;
    }

    .badge-green { background: #38a169; }
    .badge-blue  { background: #3182ce; }
    .badge-orange{ background: #dd6b20; }

    .answer-box {
        background: #f7fafc;
        border-left: 4px solid #0f3460;
        border-radius: 0 8px 8px 0;
        padding: 1.2rem 1.5rem;
        margin: 1rem 0;
        font-size: 0.97rem;
        line-height: 1.7;
        color: #2d3748;
    }

    .source-card {
        background: white;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 0.85rem 1rem;
        margin-bottom: 0.6rem;
        transition: box-shadow 0.2s;
    }

    .source-card:hover { box-shadow: 0 4px 12px rgba(0,0,0,0.1); }

    .source-meta {
        font-size: 0.78rem;
        color: #718096;
        font-family: 'IBM Plex Mono', monospace;
        margin-bottom: 0.3rem;
    }

    .source-text {
        font-size: 0.88rem;
        color: #4a5568;
        line-height: 1.55;
    }

    .metric-card {
        background: white;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 1rem;
        text-align: center;
    }

    .metric-val {
        font-size: 1.8rem;
        font-weight: 700;
        color: #0f3460;
        font-family: 'IBM Plex Mono', monospace;
    }

    .metric-label {
        font-size: 0.78rem;
        color: #718096;
        text-transform: uppercase;
        letter-spacing: 0.8px;
    }

    .suggestion-pill {
        display: inline-block;
        background: #ebf8ff;
        border: 1px solid #bee3f8;
        color: #2b6cb0;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.82rem;
        margin: 3px;
        cursor: pointer;
    }

    .stButton > button {
        background: #0f3460;
        color: white;
        border: none;
        padding: 0.6rem 2rem;
        border-radius: 6px;
        font-weight: 600;
        transition: background 0.2s;
    }

    .stButton > button:hover { background: #e94560; }

    div[data-testid="stTabs"] button[aria-selected="true"] {
        border-bottom: 3px solid #e94560 !important;
        color: #0f3460 !important;
        font-weight: 700 !important;
    }
</style>
""", unsafe_allow_html=True)


# ─── Session State ────────────────────────────────────────────────────────────

def init_state():
    defaults = {
        "pipeline": None,
        "chunks": [],
        "query_history": [],
        "experiments_run": False,
        "exp_results": {},
        "pdf_loaded": False,
        "vector_store": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_state()

if st.session_state.vector_store is None:
    st.session_state.vector_store = ChromaPolicyStore()


# ─── Sidebar ──────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("### 🎓 NUST SEECS QA System")
    st.markdown("---")

    vector_store = st.session_state.vector_store

    # API Key
    api_key = st.text_input(
        "🔑 Groq API Key",
        value=os.environ.get("GROQ_API_KEY", ""),
        type="password",
        help="Your Groq API key (model alias: gpt120oss)."
    )

    st.markdown("---")

    st.markdown("#### 🗂️ Stored Documents (ChromaDB)")
    if getattr(vector_store, "available", False):
        stored_docs = vector_store.list_documents()
        if stored_docs:
            docs_df = pd.DataFrame(
                [
                    {
                        "File": d["file_name"],
                        "Chunks": d["chunk_count"],
                        "Pages": d["page_count"],
                    }
                    for d in stored_docs
                ]
            )
            st.dataframe(docs_df, use_container_width=True, hide_index=True)
        else:
            st.caption("No documents stored yet.")
    else:
        st.caption("ChromaDB unavailable. Install chromadb to enable document persistence.")

    st.markdown("---")
    st.markdown("#### 📄 Data Ingestion")

    uploaded_pdf = st.file_uploader(
        "Upload Handbook PDF",
        type=["pdf"],
        help="Upload the UG or PG handbook PDF from NUST SEECS"
    )

    chunk_size = st.slider("Chunk Size (words)", 200, 500, 300, 50)
    chunk_overlap = st.slider("Chunk Overlap (words)", 0, 100, 50, 10)

    st.markdown("---")
    st.markdown("#### ⚙️ Retrieval Parameters")

    num_perm = st.select_slider(
        "MinHash: num_perm",
        options=[16, 32, 64, 128, 256],
        value=128,
        help="More hash functions = higher accuracy, slower build"
    )

    lsh_threshold = st.slider(
        "LSH Threshold (Jaccard)",
        0.01, 0.3, 0.05, 0.01,
        help="Lower = more candidates returned"
    )

    hamming_thresh = st.slider(
        "SimHash: Hamming Threshold",
        5, 60, 40,
        help="Higher = more results, lower precision"
    )

    st.markdown("---")
    st.markdown("#### 🔧 Extensions")
    use_pagerank = st.checkbox("PageRank Boosting", value=True)
    use_fim = st.checkbox("Frequent Itemset Mining", value=True)
    pagerank_alpha = st.slider("PageRank Boost Weight", 0.0, 0.7, 0.3, 0.05,
                               help="How much PageRank score influences final ranking")

    st.markdown("---")

    # Build Index
    build_clicked = st.button("🚀 Build Index", use_container_width=True)

    if build_clicked:
        if uploaded_pdf is None:
            st.error("Please upload a PDF first.")
        else:
            with st.spinner("Processing PDF and building indexes..."):
                uploaded_bytes = uploaded_pdf.getvalue()
                doc_hash = hashlib.sha256(uploaded_bytes).hexdigest()
                cache_dir = Path("outputs/cache")
                cache_dir.mkdir(parents=True, exist_ok=True)
                cache_path = str(cache_dir / f"{doc_hash}_chunks.json")

                existing_doc = None
                if getattr(vector_store, "available", False):
                    existing_doc = vector_store.get_document(doc_hash)

                persist_embeddings = True
                if existing_doc is not None:
                    st.warning("This document is already saved in ChromaDB. Reusing stored chunks.")
                    chunks = vector_store.get_chunks_by_document(doc_hash)
                    persist_embeddings = False
                    if not chunks:
                        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp_file:
                            tmp_file.write(uploaded_bytes)
                            tmp_path = tmp_file.name
                        chunks = ingest_pdf(
                            tmp_path,
                            chunk_size=chunk_size,
                            overlap=chunk_overlap,
                            cache_path=cache_path,
                        )
                        persist_embeddings = True
                else:
                    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp_file:
                        tmp_file.write(uploaded_bytes)
                        tmp_path = tmp_file.name
                    chunks = ingest_pdf(
                        tmp_path,
                        chunk_size=chunk_size,
                        overlap=chunk_overlap,
                        cache_path=cache_path,
                    )

                pipeline = AcademicQAPipeline(
                    num_perm=num_perm,
                    lsh_threshold=lsh_threshold,
                    simhash_bits=64,
                    simhash_hamming=hamming_thresh,
                    use_pagerank=use_pagerank,
                    use_fim=use_fim,
                    pagerank_boost_alpha=pagerank_alpha,
                    api_key=api_key
                )
                pipeline.build(
                    chunks,
                    vector_store=vector_store,
                    source_document_id=doc_hash,
                    source_file_name=uploaded_pdf.name,
                    persist_embeddings=persist_embeddings,
                )
                st.session_state.pipeline = pipeline
                st.session_state.chunks = chunks
                st.session_state.pdf_loaded = True

            st.success(f"✅ Index built! {len(chunks)} chunks indexed.")


# ─── Main Header ──────────────────────────────────────────────────────────────

st.markdown("""
<div class="main-header">
    <h1>🎓 Academic Policy QA System</h1>
    <p>Scalable Retrieval over NUST SEECS Student Handbooks · Big Data Course Project</p>
    <br>
    <span class="badge">TF-IDF</span>
    <span class="badge badge-orange">MinHash LSH</span>
    <span class="badge badge-green">SimHash</span>
    <span class="badge badge-blue">PageRank</span>
    <span class="badge badge-blue">FIM</span>
</div>
""", unsafe_allow_html=True)


# ─── Tabs ─────────────────────────────────────────────────────────────────────

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🔍 Query System",
    "⚖️ Method Comparison",
    "📊 Experiments",
    "🔗 PageRank Graph",
    "📈 Query Patterns"
])


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 1: QUERY SYSTEM
# ═══════════════════════════════════════════════════════════════════════════════

with tab1:
    if not st.session_state.pdf_loaded:
        st.info("👈 Upload a PDF and click **Build Index** in the sidebar to get started.")

        st.markdown("#### 💡 Sample Queries You Can Ask")
        sample_qs = [
            "What is the minimum GPA requirement?",
            "What happens if a student fails a course?",
            "What is the attendance policy?",
            "How many times can a course be repeated?",
            "What are the degree requirements?",
            "What is academic probation?",
        ]
        cols = st.columns(2)
        for i, q in enumerate(sample_qs):
            cols[i % 2].markdown(f"• {q}")
    else:
        pipeline = st.session_state.pipeline

        col_q, col_m = st.columns([3, 1])
        with col_q:
            question = st.text_input(
                "Ask a question about academic policies:",
                placeholder="e.g. What is the minimum GPA requirement?",
                label_visibility="collapsed"
            )
        with col_m:
            method = st.selectbox(
                "Method",
                ["tfidf", "minhash", "simhash"],
                format_func=lambda x: {"tfidf": "TF-IDF", "minhash": "MinHash LSH",
                                        "simhash": "SimHash"}[x],
                label_visibility="collapsed"
            )

        col_k, col_pr, col_btn = st.columns([1, 1, 1])
        with col_k:
            top_k = st.number_input("Top-k chunks", 1, 10, 5)
        with col_pr:
            boost = st.checkbox("PageRank Boost", value=use_pagerank)
        with col_btn:
            st.markdown("<br>", unsafe_allow_html=True)
            ask_btn = st.button("Ask →", use_container_width=True)

        # Sample query buttons
        st.markdown("**Quick queries:**")
        sample_qs = [
            "What is the minimum GPA requirement?",
            "What is the attendance policy?",
            "How many times can a course be repeated?",
            "What happens if a student fails a course?",
        ]
        q_cols = st.columns(4)
        for i, q in enumerate(sample_qs):
            if q_cols[i].button(q[:35] + "...", key=f"sq_{i}", use_container_width=True):
                question = q
                ask_btn = True

        if ask_btn and question:
            with st.spinner("Retrieving relevant chunks and generating answer..."):
                try:
                    result = pipeline.query(
                        question=question,
                        method=method,
                        top_k=top_k,
                        use_pagerank_boost=boost,
                        generate=bool(api_key)
                    )

                    # Save to history
                    st.session_state.query_history.append({
                        "question": question,
                        "method": method,
                        "time_ms": result["query_time_ms"],
                        "chunks_found": len(result["retrieved_chunks"])
                    })

                except Exception as e:
                    st.error(f"Error: {e}")
                    result = None

            if result:
                st.markdown("---")

                # Metrics row
                m1, m2, m3, m4 = st.columns(4)
                with m1:
                    st.markdown(f"""<div class="metric-card">
                        <div class="metric-val">{result['query_time_ms']:.1f}</div>
                        <div class="metric-label">Query Time (ms)</div>
                    </div>""", unsafe_allow_html=True)
                with m2:
                    st.markdown(f"""<div class="metric-card">
                        <div class="metric-val">{len(result['retrieved_chunks'])}</div>
                        <div class="metric-label">Chunks Retrieved</div>
                    </div>""", unsafe_allow_html=True)
                with m3:
                    st.markdown(f"""<div class="metric-card">
                        <div class="metric-val">{method.upper()}</div>
                        <div class="metric-label">Method Used</div>
                    </div>""", unsafe_allow_html=True)
                with m4:
                    st.markdown(f"""<div class="metric-card">
                        <div class="metric-val">{'✓' if boost else '✗'}</div>
                        <div class="metric-label">PageRank Boost</div>
                    </div>""", unsafe_allow_html=True)

                st.markdown("<br>", unsafe_allow_html=True)

                # Answer
                col_ans, col_src = st.columns([3, 2])

                with col_ans:
                    st.markdown("#### 💬 Answer")
                    if api_key:
                        st.markdown(f"""<div class="answer-box">{result['answer']}</div>""",
                                    unsafe_allow_html=True)
                    else:
                        st.warning("Add your Groq API key in the sidebar to get AI-generated answers.")
                        st.info("Showing retrieved chunks as extractive answer:")

                    if result.get("suggestions"):
                        st.markdown("**Related topics:**")
                        for s in result["suggestions"]:
                            st.markdown(f'<span class="suggestion-pill">💡 {s}</span>',
                                        unsafe_allow_html=True)

                with col_src:
                    st.markdown("#### 📄 Retrieved Chunks")
                    for i, chunk in enumerate(result["retrieved_chunks"]):
                        score = chunk.get("score", chunk.get("combined_score", 0.0))
                        pr_score = chunk.get("pagerank_score", None)
                        ham = chunk.get("hamming_dist", None)

                        meta = f"Page {chunk['page_num']} | {chunk.get('section', 'N/A')[:25]} | Score: {score:.3f}"
                        if pr_score is not None:
                            meta += f" | PR: {pr_score:.5f}"
                        if ham is not None:
                            meta += f" | HD: {ham}"

                        st.markdown(f"""
                        <div class="source-card">
                            <div class="source-meta">#{i+1} {meta}</div>
                            <div class="source-text">{chunk['text'][:220]}{'...' if len(chunk['text']) > 220 else ''}</div>
                        </div>""", unsafe_allow_html=True)

        # Query History
        if st.session_state.query_history:
            st.markdown("---")
            st.markdown("#### 📜 Query History")
            hist_df = pd.DataFrame(st.session_state.query_history)
            st.dataframe(hist_df, use_container_width=True, hide_index=True)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 2: METHOD COMPARISON
# ═══════════════════════════════════════════════════════════════════════════════

with tab2:
    st.markdown("#### ⚖️ Side-by-Side Method Comparison")

    if not st.session_state.pdf_loaded:
        st.info("Build the index first.")
    else:
        cmp_query = st.text_input(
            "Enter a query to compare all methods:",
            value="What is the minimum GPA requirement?",
            key="cmp_query"
        )
        cmp_k = st.slider("Top-k", 1, 10, 5, key="cmp_k")

        if st.button("Compare All Methods →", key="cmp_btn"):
            pipeline = st.session_state.pipeline

            with st.spinner("Running all three methods..."):
                all_results = pipeline.query_all_methods(cmp_query, top_k=cmp_k)

            # Display side by side
            c1, c2, c3 = st.columns(3)
            method_cols = [
                (c1, "tfidf", "🔵 TF-IDF (Exact)"),
                (c2, "minhash", "🟠 MinHash LSH"),
                (c3, "simhash", "🟢 SimHash")
            ]

            # Build comparison table
            rows = []
            for col, mkey, label in method_cols:
                r = all_results[mkey]
                t = r["query_time_ms"]
                chunks = r["retrieved_chunks"]

                with col:
                    st.markdown(f"**{label}**")
                    st.metric("Query Time", f"{t:.2f}ms")
                    st.metric("Results Found", len(chunks))
                    for i, c in enumerate(chunks):
                        score = c.get("score", 0.0)
                        st.markdown(f"""
                        <div class="source-card">
                            <div class="source-meta">Rank {i+1} | p{c['page_num']} | {score:.3f}</div>
                            <div class="source-text">{c['text'][:160]}...</div>
                        </div>""", unsafe_allow_html=True)

                rows.append({
                    "Method": label,
                    "Time (ms)": f"{t:.2f}",
                    "Results": len(chunks),
                    "Top Score": f"{chunks[0].get('score', 0):.3f}" if chunks else "N/A"
                })

            st.markdown("---")
            st.markdown("#### 📊 Comparison Summary")
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

            # Time bar chart
            time_data = {r["Method"]: float(r["Time (ms)"]) for r in rows}
            fig = px.bar(
                x=list(time_data.keys()),
                y=list(time_data.values()),
                color=list(time_data.keys()),
                color_discrete_sequence=["#3182ce", "#dd6b20", "#38a169"],
                labels={"x": "Method", "y": "Query Time (ms)"},
                title="Query Latency Comparison"
            )
            fig.update_layout(showlegend=False, height=300)
            st.plotly_chart(fig, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 3: EXPERIMENTS
# ═══════════════════════════════════════════════════════════════════════════════

with tab3:
    st.markdown("#### 📊 Experimental Analysis")

    if not st.session_state.pdf_loaded:
        st.info("Build the index first.")
    else:
        st.markdown("""
        Run the three required experiments:
        1. **Method Comparison** — TF-IDF vs MinHash vs SimHash (accuracy, speed, memory)
        2. **Parameter Sensitivity** — Impact of num_perm, Hamming threshold
        3. **Scalability** — Performance vs corpus size
        """)

        if st.button("🧪 Run All Experiments", use_container_width=True):
            output_dir = "outputs/experiments"
            Path(output_dir).mkdir(parents=True, exist_ok=True)

            with st.spinner("Running experiments... this may take 1-2 minutes."):
                try:
                    df1, data2, df3 = run_all_experiments(
                        st.session_state.chunks,
                        output_dir=output_dir
                    )
                    st.session_state.exp_results = {
                        "df1": df1.to_dict(),
                        "data2": data2,
                        "df3": df3.to_dict(),
                        "output_dir": output_dir
                    }
                    st.session_state.experiments_run = True
                except Exception as e:
                    st.error(f"Experiment error: {e}")

        if st.session_state.experiments_run:
            res = st.session_state.exp_results
            df1 = pd.DataFrame(res["df1"])
            df3 = pd.DataFrame(res["df3"])
            data2 = res["data2"]

            st.success("✅ Experiments complete!")

            st.markdown("##### Experiment 1: Method Comparison")
            avg_cols = st.columns(3)
            for col, name, key in zip(avg_cols,
                                       ["TF-IDF", "MinHash LSH", "SimHash"],
                                       ["tfidf", "minhash", "simhash"]):
                prec = df1[f"{key}_precision"].mean()
                latency = df1[f"{key}_time_ms"].mean()
                col.metric(f"{name} Precision@5", f"{prec:.2f}")
                col.metric(f"{name} Latency", f"{latency:.2f}ms")

            # Experiment plots
            for exp_img, title in [
                ("exp1_method_comparison.png", "Method Comparison"),
                ("exp2_parameter_sensitivity.png", "Parameter Sensitivity"),
                ("exp3_scalability.png", "Scalability Test")
            ]:
                img_path = Path(res["output_dir"]) / exp_img
                if img_path.exists():
                    st.markdown(f"##### {title}")
                    st.image(str(img_path), use_container_width=True)

            st.markdown("##### Scalability Data")
            st.dataframe(df3[["corpus_size", "tfidf_build_s", "minhash_build_s",
                               "simhash_build_s", "tfidf_query_ms",
                               "minhash_query_ms", "simhash_query_ms"]].round(3),
                         use_container_width=True, hide_index=True)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 4: PAGERANK GRAPH
# ═══════════════════════════════════════════════════════════════════════════════

with tab4:
    st.markdown("#### 🔗 PageRank — Section Importance Graph")

    if not st.session_state.pdf_loaded or not use_pagerank:
        st.info("Build the index with PageRank enabled to view this tab.")
    else:
        pipeline = st.session_state.pipeline
        if pipeline.pagerank and pipeline.pagerank.scores:
            scores = pipeline.pagerank.scores
            chunks = st.session_state.chunks

            # Top sections table
            top_sections = pipeline.pagerank.top_sections(chunks, top_n=15)

            st.markdown("##### 🏆 Most Important Handbook Sections")
            rows = []
            for s in top_sections:
                rows.append({
                    "Rank": len(rows) + 1,
                    "Section": s.get("section", "Unknown")[:40],
                    "Page": s["page_num"],
                    "PageRank Score": f"{s['pagerank_score']:.6f}",
                    "Preview": s["text"][:80] + "..."
                })
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

            # Generate graph image
            img_path = "outputs/pagerank_graph.png"
            Path("outputs").mkdir(exist_ok=True)

            with st.spinner("Generating PageRank visualization..."):
                try:
                    pipeline.pagerank.plot(output_path=img_path)
                    if Path(img_path).exists():
                        st.image(img_path, use_container_width=True)
                except Exception as e:
                    st.warning(f"Could not generate graph: {e}")

            # PageRank score distribution
            score_vals = list(scores.values())
            fig = px.histogram(
                x=score_vals,
                nbins=30,
                title="Distribution of PageRank Scores Across Chunks",
                labels={"x": "PageRank Score", "y": "Count"},
                color_discrete_sequence=["#0f3460"]
            )
            fig.update_layout(height=300)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("PageRank scores not computed yet. Rebuild index with PageRank enabled.")


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 5: QUERY PATTERNS (FIM)
# ═══════════════════════════════════════════════════════════════════════════════

with tab5:
    st.markdown("#### 📈 Frequent Itemset Mining — Policy Term Patterns")

    if not st.session_state.pdf_loaded or not use_fim:
        st.info("Build the index with FIM enabled to view this tab.")
    else:
        pipeline = st.session_state.pipeline
        if pipeline.fim and pipeline.fim.frequent is not None:
            fim = pipeline.fim

            # Top patterns
            st.markdown("##### 🔄 Most Frequent Policy Term Co-occurrences")
            patterns = fim.top_patterns(top_n=20)
            if patterns:
                rows = [{"Rank": i+1, "Terms": ", ".join(p["itemset"]),
                         "Support": f"{p['support']:.2f}",
                         "Frequency (%)": f"{p['support']*100:.1f}%"}
                        for i, p in enumerate(patterns)]
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

            # FIM plots
            col1, col2 = st.columns(2)
            with col1:
                img = "outputs/fim_itemsets.png"
                Path("outputs").mkdir(exist_ok=True)
                try:
                    fim.plot_itemsets(output_path=img)
                    if Path(img).exists():
                        st.image(img, use_container_width=True)
                except Exception as e:
                    st.warning(f"Plot error: {e}")

            with col2:
                img2 = "outputs/fim_rules.png"
                try:
                    fim.plot_rules(output_path=img2)
                    if Path(img2).exists():
                        st.image(img2, use_container_width=True)
                    elif fim.rules is None or len(fim.rules) == 0:
                        st.info("No association rules found at current confidence threshold.")
                except Exception as e:
                    st.warning(f"Rules plot error: {e}")

            # Live query suggestion test
            st.markdown("---")
            st.markdown("##### 💡 Query Suggestion Demo")
            test_q = st.text_input("Type a query to see related policy suggestions:",
                                    value="What is the GPA requirement?",
                                    key="fim_test")
            if test_q:
                suggestions = fim.suggest(test_q, top_n=5)
                if suggestions:
                    for s in suggestions:
                        st.markdown(f'<span class="suggestion-pill">💡 {s}</span>',
                                    unsafe_allow_html=True)
                else:
                    st.info("No suggestions for this query pattern.")
        else:
            st.info("FIM not computed. Rebuild index with FIM enabled.")


# ─── Footer ───────────────────────────────────────────────────────────────────

st.markdown("---")
st.markdown("""
<div style="text-align:center; color:#a0aec0; font-size:0.8rem; padding:1rem 0;">
    Academic Policy QA System · Big Data Analysis Project · NUST SEECS<br>
    Built with MinHash LSH · SimHash · TF-IDF · PageRank · Frequent Itemset Mining · Groq API
</div>
""", unsafe_allow_html=True)
