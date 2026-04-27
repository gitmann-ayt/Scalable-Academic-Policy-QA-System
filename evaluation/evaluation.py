"""
Module 10: Evaluation
----------------------
Provides quantitative and manual evaluation utilities for 10-15 queries.
"""

from pathlib import Path
from typing import Dict, List

import pandas as pd

from indexing.tfidf_retriever import TFIDFRetriever
from indexing.minhash_retriever import MinHashLSHRetriever
from indexing.simhash_retriever import SimHashRetriever


DEFAULT_EVAL_QUERIES = [
    "What is the minimum GPA requirement?",
    "What is the attendance policy?",
    "How many times can a course be repeated?",
    "What is academic probation?",
    "What happens if a student fails a course?",
    "What are the degree completion requirements?",
    "Is thesis mandatory for graduation?",
    "How are grades calculated?",
    "What is the policy on course withdrawal?",
    "What are registration deadlines?",
    "What is the policy for internship credits?",
    "What are scholarship eligibility requirements?",
]


def precision_at_k(retrieved_ids: List[int], relevant_ids: List[int], k: int) -> float:
    top_k = retrieved_ids[:k]
    hits = sum(1 for rid in top_k if rid in relevant_ids)
    return hits / k if k > 0 else 0.0


def run_quantitative_evaluation(chunks: List[Dict], queries: List[str] = None, top_k: int = 5) -> pd.DataFrame:
    """
    Quantitative evaluation using TF-IDF top-k as reference baseline.
    """
    eval_queries = queries or DEFAULT_EVAL_QUERIES

    tfidf = TFIDFRetriever()
    tfidf.build_index(chunks)

    minhash = MinHashLSHRetriever(num_perm=128, threshold=0.05)
    minhash.build_index(chunks)

    simhash = SimHashRetriever(bits=64, hamming_threshold=40)
    simhash.build_index(chunks)

    rows = []
    for query in eval_queries:
        tfidf_results, tfidf_t = tfidf.query(query, top_k=top_k)
        minhash_results, minhash_t = minhash.query(query, top_k=top_k)
        simhash_results, simhash_t = simhash.query_all(query, top_k=top_k)

        tfidf_ids = [r["chunk_id"] for r in tfidf_results]
        minhash_ids = [r["chunk_id"] for r in minhash_results]
        simhash_ids = [r["chunk_id"] for r in simhash_results]

        rows.append(
            {
                "query": query,
                "tfidf_time_ms": tfidf_t * 1000,
                "minhash_time_ms": minhash_t * 1000,
                "simhash_time_ms": simhash_t * 1000,
                "minhash_precision_at_k": precision_at_k(minhash_ids, tfidf_ids, top_k),
                "simhash_precision_at_k": precision_at_k(simhash_ids, tfidf_ids, top_k),
            }
        )

    return pd.DataFrame(rows)


def build_manual_evaluation_sheet(
    chunks: List[Dict],
    output_csv: str = "outputs/evaluation/manual_evaluation_sheet.csv",
    queries: List[str] = None,
    top_k: int = 5,
) -> pd.DataFrame:
    """
    Creates a manual annotation sheet for correctness and relevance scoring.

    Score scale:
      1 = poor, 5 = excellent
    """
    eval_queries = queries or DEFAULT_EVAL_QUERIES

    tfidf = TFIDFRetriever()
    tfidf.build_index(chunks)

    minhash = MinHashLSHRetriever(num_perm=128, threshold=0.05)
    minhash.build_index(chunks)

    simhash = SimHashRetriever(bits=64, hamming_threshold=40)
    simhash.build_index(chunks)

    records = []
    for query in eval_queries:
        method_results = {
            "tfidf": tfidf.query(query, top_k=top_k)[0],
            "minhash": minhash.query(query, top_k=top_k)[0],
            "simhash": simhash.query_all(query, top_k=top_k)[0],
        }

        for method, results in method_results.items():
            top_preview = " | ".join(
                [
                    f"p{r.get('page_num', '?')}:{r.get('text', '')[:80].replace(',', ' ')}"
                    for r in results[:3]
                ]
            )
            records.append(
                {
                    "query": query,
                    "method": method,
                    "top_sources_preview": top_preview,
                    "manual_correctness_1_to_5": "",
                    "manual_relevance_1_to_5": "",
                    "notes": "",
                }
            )

    df = pd.DataFrame(records)
    out = Path(output_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return df


def summarize_manual_sheet(csv_path: str) -> Dict:
    """Summarize completed manual evaluation sheet."""
    df = pd.read_csv(csv_path)

    for col in ["manual_correctness_1_to_5", "manual_relevance_1_to_5"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    summary = {
        "num_rows": int(len(df)),
        "completed_rows": int(df[["manual_correctness_1_to_5", "manual_relevance_1_to_5"]].dropna().shape[0]),
        "avg_correctness": float(df["manual_correctness_1_to_5"].mean()) if not df["manual_correctness_1_to_5"].dropna().empty else 0.0,
        "avg_relevance": float(df["manual_relevance_1_to_5"].mean()) if not df["manual_relevance_1_to_5"].dropna().empty else 0.0,
    }

    by_method = (
        df.groupby("method")[["manual_correctness_1_to_5", "manual_relevance_1_to_5"]]
        .mean(numeric_only=True)
        .fillna(0.0)
        .reset_index()
    )
    summary["by_method"] = by_method.to_dict(orient="records")
    return summary


if __name__ == "__main__":
    print("Evaluation module ready.")
