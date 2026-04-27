"""
Module 8: Experiments & Analysis
----------------------------------
Runs all required comparisons:
1. TF-IDF vs MinHash LSH vs SimHash (accuracy, time, memory)
2. Parameter sensitivity (num_perm, bands, hamming_threshold)
3. Scalability test (corpus size vs performance)

Outputs: graphs saved to outputs/experiments/
"""

import time
import json
import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Dict
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from indexing.tfidf_retriever import TFIDFRetriever
from indexing.minhash_retriever import MinHashLSHRetriever
from indexing.simhash_retriever import SimHashRetriever
from preprocessing.ingestion import simulate_larger_corpus


# ─── Evaluation helpers ──────────────────────────────────────────────────────

def precision_at_k(retrieved_ids: List[int], relevant_ids: List[int], k: int) -> float:
    """Precision@k: fraction of top-k retrieved that are relevant."""
    top_k = retrieved_ids[:k]
    hits = sum(1 for rid in top_k if rid in relevant_ids)
    return hits / k if k > 0 else 0.0


def recall_at_k(retrieved_ids: List[int], relevant_ids: List[int], k: int) -> float:
    """Recall@k: fraction of relevant found in top-k."""
    top_k = retrieved_ids[:k]
    hits = sum(1 for rid in top_k if rid in relevant_ids)
    return hits / len(relevant_ids) if relevant_ids else 0.0


def get_tfidf_ground_truth(chunks: List[Dict], query: str, top_k: int = 5) -> List[int]:
    """Use TF-IDF as ground truth for approximate method evaluation."""
    retriever = TFIDFRetriever()
    retriever.build_index(chunks)
    results, _ = retriever.query(query, top_k=top_k)
    return [r["chunk_id"] for r in results]


# ─── Experiment 1: Method Comparison ─────────────────────────────────────────

def experiment_method_comparison(chunks: List[Dict], queries: List[str],
                                  top_k: int = 5, output_dir: str = ".") -> pd.DataFrame:
    """
    Compare TF-IDF vs MinHash LSH vs SimHash on:
    - Precision@k (vs TF-IDF ground truth)
    - Query latency (ms)
    - Memory usage (MB)
    """
    print("\n" + "="*60)
    print("EXPERIMENT 1: Method Comparison")
    print("="*60)

    # Build indexes
    tfidf = TFIDFRetriever()
    tfidf.build_index(chunks)

    minhash = MinHashLSHRetriever(num_perm=128, threshold=0.05)
    minhash.build_index(chunks)

    simhash = SimHashRetriever(bits=64, hamming_threshold=40)
    simhash.build_index(chunks)

    results = []

    for query in queries:
        # Ground truth from TF-IDF
        gt_results, _ = tfidf.query(query, top_k=top_k)
        gt_ids = [r["chunk_id"] for r in gt_results]

        # TF-IDF
        t_results, t_time = tfidf.query(query, top_k=top_k)
        t_ids = [r["chunk_id"] for r in t_results]

        # MinHash
        m_results, m_time = minhash.query(query, top_k=top_k)
        m_ids = [r["chunk_id"] for r in m_results]

        # SimHash
        s_results, s_time = simhash.query_all(query, top_k=top_k)
        s_ids = [r["chunk_id"] for r in s_results]

        results.append({
            "query": query[:40],
            "tfidf_precision": precision_at_k(t_ids, gt_ids, top_k),
            "minhash_precision": precision_at_k(m_ids, gt_ids, top_k),
            "simhash_precision": precision_at_k(s_ids, gt_ids, top_k),
            "tfidf_time_ms": t_time * 1000,
            "minhash_time_ms": m_time * 1000,
            "simhash_time_ms": s_time * 1000,
        })

    df = pd.DataFrame(results)

    # Memory
    mem = {
        "TF-IDF": tfidf.get_memory_usage(),
        "MinHash LSH": minhash.get_memory_usage(),
        "SimHash": simhash.get_memory_usage()
    }

    # ── Plot 1: Precision@k comparison ──
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    methods = ['TF-IDF', 'MinHash LSH', 'SimHash']
    prec_cols = ['tfidf_precision', 'minhash_precision', 'simhash_precision']
    time_cols = ['tfidf_time_ms', 'minhash_time_ms', 'simhash_time_ms']

    # Precision
    prec_means = [df[c].mean() for c in prec_cols]
    bars = axes[0].bar(methods, prec_means, color=['#2196F3', '#FF9800', '#4CAF50'],
                       edgecolor='black', alpha=0.85)
    for bar, val in zip(bars, prec_means):
        axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                     f'{val:.2f}', ha='center', fontsize=10, fontweight='bold')
    axes[0].set_title(f'Precision@{top_k} (avg over {len(queries)} queries)', fontweight='bold')
    axes[0].set_ylim(0, 1.15)
    axes[0].set_ylabel('Precision@k')

    # Latency
    time_means = [df[c].mean() for c in time_cols]
    bars2 = axes[1].bar(methods, time_means, color=['#2196F3', '#FF9800', '#4CAF50'],
                        edgecolor='black', alpha=0.85)
    for bar, val in zip(bars2, time_means):
        axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                     f'{val:.2f}ms', ha='center', fontsize=9, fontweight='bold')
    axes[1].set_title('Avg Query Latency (ms)', fontweight='bold')
    axes[1].set_ylabel('Time (ms)')

    # Memory
    bars3 = axes[2].bar(list(mem.keys()), list(mem.values()),
                        color=['#2196F3', '#FF9800', '#4CAF50'],
                        edgecolor='black', alpha=0.85)
    for bar, val in zip(bars3, mem.values()):
        axes[2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                     f'{val:.3f}MB', ha='center', fontsize=9, fontweight='bold')
    axes[2].set_title('Index Memory Usage (MB)', fontweight='bold')
    axes[2].set_ylabel('Memory (MB)')

    plt.suptitle('Experiment 1: TF-IDF vs MinHash LSH vs SimHash', fontsize=14,
                 fontweight='bold', y=1.02)
    plt.tight_layout()
    out_path = Path(output_dir) / "exp1_method_comparison.png"
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[Exp1] Plot saved → {out_path}")

    return df


# ─── Experiment 2: Parameter Sensitivity ─────────────────────────────────────

def experiment_parameter_sensitivity(chunks: List[Dict], queries: List[str],
                                      output_dir: str = ".") -> Dict:
    """
    Analyze impact of:
    - Number of hash functions (MinHash num_perm)
    - Number of LSH bands (MinHash)
    - Hamming threshold (SimHash)
    """
    print("\n" + "="*60)
    print("EXPERIMENT 2: Parameter Sensitivity")
    print("="*60)

    # Ground truth
    tfidf = TFIDFRetriever()
    tfidf.build_index(chunks)
    gt = {}
    for q in queries:
        res, _ = tfidf.query(q, top_k=5)
        gt[q] = [r["chunk_id"] for r in res]

    # 2a: MinHash num_perm sensitivity
    num_perms = [16, 32, 64, 128, 256]
    perm_precisions = []
    perm_times = []

    for num_perm in num_perms:
        retriever = MinHashLSHRetriever(num_perm=num_perm, threshold=0.05)
        retriever.build_index(chunks)
        prec_list, time_list = [], []
        for q in queries:
            res, t = retriever.query(q, top_k=5)
            ids = [r["chunk_id"] for r in res]
            prec_list.append(precision_at_k(ids, gt[q], 5))
            time_list.append(t * 1000)
        perm_precisions.append(np.mean(prec_list))
        perm_times.append(np.mean(time_list))
        print(f"  num_perm={num_perm}: precision={np.mean(prec_list):.3f}, time={np.mean(time_list):.2f}ms")

    # 2b: MinHash LSH bands sensitivity
    lsh_bands = [8, 16, 32, 64]
    band_precisions = []
    band_times = []

    for bands in lsh_bands:
        retriever = MinHashLSHRetriever(num_perm=128, num_bands=bands)
        retriever.build_index(chunks)
        prec_list, time_list = [], []
        for q in queries:
            res, t = retriever.query(q, top_k=5)
            ids = [r["chunk_id"] for r in res]
            prec_list.append(precision_at_k(ids, gt[q], 5))
            time_list.append(t * 1000)
        band_precisions.append(np.mean(prec_list))
        band_times.append(np.mean(time_list))
        print(f"  lsh_bands={bands}: precision={np.mean(prec_list):.3f}, time={np.mean(time_list):.2f}ms")

    # 2c: SimHash Hamming threshold sensitivity
    thresholds = [10, 20, 30, 40, 50, 60]
    thresh_precisions = []
    thresh_recalls = []

    for thresh in thresholds:
        retriever = SimHashRetriever(bits=64, hamming_threshold=thresh)
        retriever.build_index(chunks)
        prec_list, rec_list = [], []
        for q in queries:
            res, _ = retriever.query_all(q, top_k=5)
            ids = [r["chunk_id"] for r in res]
            prec_list.append(precision_at_k(ids, gt[q], 5))
            rec_list.append(recall_at_k(ids, gt[q], 5))
        thresh_precisions.append(np.mean(prec_list))
        thresh_recalls.append(np.mean(rec_list))
        print(f"  hamming_thresh={thresh}: precision={np.mean(prec_list):.3f}, recall={np.mean(rec_list):.3f}")

    # ── Plot ──
    fig, axes = plt.subplots(1, 3, figsize=(20, 5))

    # MinHash num_perm
    ax1 = axes[0]
    ax1_twin = ax1.twinx()
    ax1.plot(num_perms, perm_precisions, 'o-', color='#2196F3', linewidth=2, label='Precision@5')
    ax1_twin.plot(num_perms, perm_times, 's--', color='#FF5722', linewidth=2, label='Latency (ms)')
    ax1.set_xlabel('Number of Hash Functions (num_perm)', fontsize=11)
    ax1.set_ylabel('Precision@5', color='#2196F3', fontsize=11)
    ax1_twin.set_ylabel('Latency (ms)', color='#FF5722', fontsize=11)
    ax1.set_title('MinHash: num_perm vs Precision & Speed', fontweight='bold')
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax1_twin.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='center right')
    ax1.set_ylim(0, 1)

    # LSH bands
    ax2 = axes[1]
    ax2_twin = ax2.twinx()
    ax2.plot(lsh_bands, band_precisions, 'o-', color='#FF9800', linewidth=2, label='Precision@5')
    ax2_twin.plot(lsh_bands, band_times, 's--', color='#607D8B', linewidth=2, label='Latency (ms)')
    ax2.set_xlabel('LSH Bands', fontsize=11)
    ax2.set_ylabel('Precision@5', color='#FF9800', fontsize=11)
    ax2_twin.set_ylabel('Latency (ms)', color='#607D8B', fontsize=11)
    ax2.set_title('MinHash: LSH Bands vs Precision & Speed', fontweight='bold')
    lines3, labels3 = ax2.get_legend_handles_labels()
    lines4, labels4 = ax2_twin.get_legend_handles_labels()
    ax2.legend(lines3 + lines4, labels3 + labels4, loc='center right')
    ax2.set_ylim(0, 1)

    # SimHash threshold
    ax3 = axes[2]
    ax3.plot(thresholds, thresh_precisions, 'o-', color='#4CAF50', linewidth=2, label='Precision@5')
    ax3.plot(thresholds, thresh_recalls, 's--', color='#9C27B0', linewidth=2, label='Recall@5')
    ax3.set_xlabel('Hamming Distance Threshold', fontsize=11)
    ax3.set_ylabel('Score', fontsize=11)
    ax3.set_title('SimHash: Hamming Threshold vs Precision & Recall', fontweight='bold')
    ax3.legend()
    ax3.set_ylim(0, 1)

    plt.suptitle('Experiment 2: Parameter Sensitivity Analysis', fontsize=14,
                 fontweight='bold', y=1.02)
    plt.tight_layout()
    out_path = Path(output_dir) / "exp2_parameter_sensitivity.png"
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[Exp2] Plot saved → {out_path}")

    return {
        "num_perms": num_perms,
        "perm_precisions": perm_precisions,
        "perm_times": perm_times,
        "lsh_bands": lsh_bands,
        "band_precisions": band_precisions,
        "band_times": band_times,
        "thresholds": thresholds,
        "thresh_precisions": thresh_precisions,
        "thresh_recalls": thresh_recalls
    }


# ─── Experiment 3: Scalability Test ──────────────────────────────────────────

def experiment_scalability(base_chunks: List[Dict], queries: List[str],
                            multipliers: List[int] = None,
                            output_dir: str = ".") -> pd.DataFrame:
    """
    Test how build time and query time scale with corpus size.
    Simulates larger corpora by duplicating base chunks.
    """
    if multipliers is None:
        multipliers = [1, 2, 5, 10]

    print("\n" + "="*60)
    print("EXPERIMENT 3: Scalability Test")
    print("="*60)

    results = []

    for mult in multipliers:
        if mult == 1:
            corpus = base_chunks
        else:
            corpus = simulate_larger_corpus(base_chunks, multiplier=mult)

        n = len(corpus)
        print(f"\n  Corpus size: {n} chunks (x{mult})")

        # TF-IDF
        t = TFIDFRetriever()
        build_t = t.build_index(corpus)
        q_times_t = []
        for q in queries[:5]:
            _, qt = t.query(q, top_k=5)
            q_times_t.append(qt * 1000)

        # MinHash
        m = MinHashLSHRetriever(num_perm=64, threshold=0.05)
        build_m = m.build_index(corpus)
        q_times_m = []
        for q in queries[:5]:
            _, qt = m.query(q, top_k=5)
            q_times_m.append(qt * 1000)

        # SimHash
        s = SimHashRetriever(bits=64, hamming_threshold=40)
        build_s = s.build_index(corpus)
        q_times_s = []
        for q in queries[:5]:
            _, qt = s.query_all(q, top_k=5)
            q_times_s.append(qt * 1000)

        results.append({
            "multiplier": mult,
            "corpus_size": n,
            "tfidf_build_s": build_t,
            "minhash_build_s": build_m,
            "simhash_build_s": build_s,
            "tfidf_query_ms": np.mean(q_times_t),
            "minhash_query_ms": np.mean(q_times_m),
            "simhash_query_ms": np.mean(q_times_s),
            "tfidf_mem_mb": t.get_memory_usage(),
            "minhash_mem_mb": m.get_memory_usage(),
            "simhash_mem_mb": s.get_memory_usage(),
        })
        print(f"    TF-IDF: build={build_t:.2f}s, query={np.mean(q_times_t):.2f}ms")
        print(f"    MinHash: build={build_m:.2f}s, query={np.mean(q_times_m):.2f}ms")
        print(f"    SimHash: build={build_s:.2f}s, query={np.mean(q_times_s):.2f}ms")

    df = pd.DataFrame(results)

    # ── Plot ──
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    sizes = df["corpus_size"].tolist()

    colors = {'TF-IDF': '#2196F3', 'MinHash LSH': '#FF9800', 'SimHash': '#4CAF50'}

    # Build time
    axes[0].plot(sizes, df["tfidf_build_s"], 'o-', color=colors['TF-IDF'], linewidth=2, label='TF-IDF')
    axes[0].plot(sizes, df["minhash_build_s"], 's-', color=colors['MinHash LSH'], linewidth=2, label='MinHash LSH')
    axes[0].plot(sizes, df["simhash_build_s"], '^-', color=colors['SimHash'], linewidth=2, label='SimHash')
    axes[0].set_xlabel('Corpus Size (chunks)', fontsize=11)
    axes[0].set_ylabel('Build Time (seconds)', fontsize=11)
    axes[0].set_title('Index Build Time vs Corpus Size', fontweight='bold')
    axes[0].legend()

    # Query time
    axes[1].plot(sizes, df["tfidf_query_ms"], 'o-', color=colors['TF-IDF'], linewidth=2, label='TF-IDF')
    axes[1].plot(sizes, df["minhash_query_ms"], 's-', color=colors['MinHash LSH'], linewidth=2, label='MinHash LSH')
    axes[1].plot(sizes, df["simhash_query_ms"], '^-', color=colors['SimHash'], linewidth=2, label='SimHash')
    axes[1].set_xlabel('Corpus Size (chunks)', fontsize=11)
    axes[1].set_ylabel('Avg Query Latency (ms)', fontsize=11)
    axes[1].set_title('Query Latency vs Corpus Size', fontweight='bold')
    axes[1].legend()

    # Memory
    axes[2].plot(sizes, df["tfidf_mem_mb"], 'o-', color=colors['TF-IDF'], linewidth=2, label='TF-IDF')
    axes[2].plot(sizes, df["minhash_mem_mb"], 's-', color=colors['MinHash LSH'], linewidth=2, label='MinHash LSH')
    axes[2].plot(sizes, df["simhash_mem_mb"], '^-', color=colors['SimHash'], linewidth=2, label='SimHash')
    axes[2].set_xlabel('Corpus Size (chunks)', fontsize=11)
    axes[2].set_ylabel('Memory Usage (MB)', fontsize=11)
    axes[2].set_title('Memory Usage vs Corpus Size', fontweight='bold')
    axes[2].legend()

    plt.suptitle('Experiment 3: Scalability Analysis', fontsize=14,
                 fontweight='bold', y=1.02)
    plt.tight_layout()
    out_path = Path(output_dir) / "exp3_scalability.png"
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[Exp3] Plot saved → {out_path}")

    return df


# ─── Run All Experiments ──────────────────────────────────────────────────────

def run_all_experiments(chunks: List[Dict], output_dir: str = "outputs/experiments"):
    """Run all 3 experiments and save results."""
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    sample_queries = [
        "What is the minimum GPA requirement?",
        "What happens if a student fails a course?",
        "What is the attendance policy?",
        "How many times can a course be repeated?",
        "What are the degree requirements?",
        "What is academic probation?",
        "How are grades calculated?",
        "What is the thesis requirement?",
    ]

    print(f"Running experiments on {len(chunks)} chunks, {len(sample_queries)} queries...")

    df1 = experiment_method_comparison(chunks, sample_queries, output_dir=output_dir)
    data2 = experiment_parameter_sensitivity(chunks, sample_queries, output_dir=output_dir)
    df3 = experiment_scalability(chunks, sample_queries, output_dir=output_dir)

    # Save summary
    summary = {
        "num_chunks": len(chunks),
        "num_queries": len(sample_queries),
        "exp1_avg_tfidf_precision": float(df1["tfidf_precision"].mean()),
        "exp1_avg_minhash_precision": float(df1["minhash_precision"].mean()),
        "exp1_avg_simhash_precision": float(df1["simhash_precision"].mean()),
    }

    with open(Path(output_dir) / "experiment_summary.json", 'w') as f:
        json.dump(summary, f, indent=2)

    print("\n" + "="*60)
    print("ALL EXPERIMENTS COMPLETE")
    print(f"Results saved to: {output_dir}")
    print("="*60)

    return df1, data2, df3
