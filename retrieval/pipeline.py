"""
Module 9: Query Pipeline Orchestrator
----------------------------------------
Ties all modules together. Handles index building and query routing
across all three retrieval methods + PageRank boosting.
"""

import os
import json
import pickle
from pathlib import Path
from typing import List, Dict, Optional, Tuple

from preprocessing.ingestion import ingest_pdf
from indexing.tfidf_retriever import TFIDFRetriever
from indexing.minhash_retriever import MinHashLSHRetriever
from indexing.simhash_retriever import SimHashRetriever
from utils.pagerank_ranker import PageRankRanker
from utils.frequent_itemsets import FrequentItemsetMiner
from utils.answer_generator import generate_answer


class AcademicQAPipeline:
    """
    Full pipeline: ingest → index → retrieve → rank → answer.
    """

    def __init__(self,
                 num_perm: int = 128,
                 lsh_threshold: float = 0.05,
                 simhash_bits: int = 64,
                 simhash_hamming: int = 40,
                 use_pagerank: bool = True,
                 use_fim: bool = True,
                 pagerank_boost_alpha: float = 0.3,
                 fim_min_support: float = 0.1,
                 api_key: Optional[str] = None):

        self.num_perm = num_perm
        self.lsh_threshold = lsh_threshold
        self.simhash_bits = simhash_bits
        self.simhash_hamming = simhash_hamming
        self.use_pagerank = use_pagerank
        self.use_fim = use_fim
        self.pagerank_boost_alpha = pagerank_boost_alpha
        self.fim_min_support = fim_min_support
        self.api_key = api_key or os.environ.get("GROQ_API_KEY", "")

        self.chunks: List[Dict] = []
        self.tfidf = TFIDFRetriever()
        self.minhash = MinHashLSHRetriever(num_perm=num_perm, threshold=lsh_threshold)
        self.simhash = SimHashRetriever(bits=simhash_bits, hamming_threshold=simhash_hamming)
        self.pagerank = PageRankRanker(boost_alpha=pagerank_boost_alpha) if use_pagerank else None
        self.fim = FrequentItemsetMiner(min_support=fim_min_support) if use_fim else None

        self._built = False

    def build(
        self,
        chunks: List[Dict],
        vector_store=None,
        source_document_id: Optional[str] = None,
        source_file_name: str = "uploaded.pdf",
        persist_embeddings: bool = True,
    ):
        """Build all indexes from provided chunks and optionally persist TF-IDF vectors."""
        self.chunks = chunks
        print(f"\n[Pipeline] Building indexes for {len(chunks)} chunks...")

        self.tfidf.build_index(chunks)

        if (
            persist_embeddings
            and vector_store is not None
            and getattr(vector_store, "available", False)
            and source_document_id
        ):
            try:
                vector_store.upsert_tfidf_chunks(
                    document_id=source_document_id,
                    file_name=source_file_name,
                    chunks=chunks,
                    tfidf_matrix=self.tfidf.tfidf_matrix,
                )
                vector_store.register_document(
                    document_id=source_document_id,
                    file_name=source_file_name,
                    chunk_count=len(chunks),
                    page_count=len({c.get("page_num") for c in chunks}),
                )
                print("[Pipeline] Persisted TF-IDF vectors to ChromaDB")
            except Exception as exc:
                print(f"[Pipeline] ChromaDB persistence skipped: {exc}")

        self.minhash.build_index(chunks)
        self.simhash.build_index(chunks)

        if self.use_pagerank and self.pagerank:
            print("[Pipeline] Computing PageRank...")
            self.pagerank.fit(chunks)

        if self.use_fim and self.fim:
            print("[Pipeline] Running Frequent Itemset Mining...")
            self.fim.fit(chunks)

        self._built = True
        print("[Pipeline] All indexes ready!\n")

    def build_from_pdf(self, pdf_path: str, chunk_size: int = 300,
                       overlap: int = 50, cache_path: str = None):
        """Convenience: ingest PDF then build."""
        chunks = ingest_pdf(pdf_path, chunk_size=chunk_size,
                            overlap=overlap, cache_path=cache_path)
        self.build(chunks)
        return chunks

    def query(self, question: str, method: str = "tfidf",
              top_k: int = 5, use_pagerank_boost: bool = True,
              generate: bool = True) -> Dict:
        """
        Full query: retrieve → (optionally boost) → generate answer.

        Args:
            question:           User query string.
            method:             'tfidf', 'minhash', or 'simhash'.
            top_k:              Number of chunks to retrieve.
            use_pagerank_boost: Re-rank results with PageRank scores.
            generate:           If True, call Groq API for answer.

        Returns:
            Dict with answer, sources, timings, suggestions.
        """
        if not self._built:
            raise RuntimeError("Pipeline not built. Call build() or build_from_pdf() first.")

        # ── Retrieval ──
        if method == "tfidf":
            results, query_time = self.tfidf.query(question, top_k=top_k * 2)
        elif method == "minhash":
            results, query_time = self.minhash.query(question, top_k=top_k * 2)
        elif method == "simhash":
            results, query_time = self.simhash.query_all(question, top_k=top_k * 2)
        else:
            raise ValueError(f"Unknown method: {method}. Use 'tfidf', 'minhash', or 'simhash'.")

        # ── PageRank Boost ──
        if use_pagerank_boost and self.use_pagerank and self.pagerank and results:
            results = self.pagerank.boost(results)

        # Trim to top_k
        results = results[:top_k]

        # ── Query Suggestions (FIM) ──
        suggestions = []
        if self.use_fim and self.fim:
            suggestions = self.fim.suggest(question, top_n=3)

        # ── Answer Generation ──
        if generate and results:
            answer_data = generate_answer(
                question=question,
                chunks=results,
                api_key=self.api_key,
                method_used=method.upper()
            )
        else:
            answer_data = {
                "answer": "Retrieval complete. Enable answer generation to get AI answers.",
                "sources": [],
                "method": method,
                "num_chunks_used": 0
            }

        return {
            "question": question,
            "method": method,
            "retrieved_chunks": results,
            "query_time_ms": query_time * 1000,
            "answer": answer_data.get("answer", ""),
            "sources": answer_data.get("sources", []),
            "suggestions": suggestions,
            "top_k": top_k,
        }

    def query_all_methods(self, question: str, top_k: int = 5) -> Dict:
        """
        Run the same query through all three methods and compare results.
        Useful for side-by-side comparison.
        """
        results = {}
        for method in ["tfidf", "minhash", "simhash"]:
            results[method] = self.query(
                question, method=method, top_k=top_k,
                use_pagerank_boost=False, generate=False
            )
        return results

    def save(self, directory: str):
        """Save the full pipeline state."""
        Path(directory).mkdir(parents=True, exist_ok=True)
        with open(f"{directory}/pipeline.pkl", 'wb') as f:
            pickle.dump(self, f)
        with open(f"{directory}/chunks.json", 'w') as f:
            json.dump(self.chunks, f)
        print(f"[Pipeline] Saved to {directory}/")

    @staticmethod
    def load(directory: str) -> 'AcademicQAPipeline':
        with open(f"{directory}/pipeline.pkl", 'rb') as f:
            return pickle.load(f)


if __name__ == "__main__":
    # Quick smoke test with dummy chunks
    import sys
    sys.path.insert(0, '.')

    dummy_chunks = [
        {"chunk_id": i, "page_num": i+1, "section": f"Section {i}",
         "text": f"Chunk {i}: The minimum GPA requirement is 2.0. Students must attend classes regularly. Course repetition is allowed twice. Degree requirements include thesis completion.",
         "word_count": 25}
        for i in range(20)
    ]

    # Override some chunks with diverse content
    dummy_chunks[0]["text"] = "The minimum GPA requirement for all undergraduate students is 2.0 on a 4.0 scale. Students on probation must improve their GPA every semester."
    dummy_chunks[1]["text"] = "Attendance policy requires students to attend at least 80 percent of all scheduled class sessions or face grade deduction."
    dummy_chunks[2]["text"] = "Course repetition is permitted a maximum of two times per course. Students must obtain advisor approval before repeating a course."
    dummy_chunks[3]["text"] = "Students who fail to meet the minimum GPA requirement will be placed on academic probation for the next semester."

    pipeline = AcademicQAPipeline(use_pagerank=True, use_fim=True)
    pipeline.build(dummy_chunks)

    # Test retrieval without API call
    result = pipeline.query("What is the minimum GPA?", method="tfidf",
                             top_k=3, generate=False)
    print(f"\nQuery: {result['question']}")
    print(f"Method: {result['method']} | Time: {result['query_time_ms']:.2f}ms")
    print(f"Top chunks:")
    for c in result["retrieved_chunks"]:
        print(f"  [{c.get('score', 0):.3f}] {c['text'][:80]}...")
    print(f"Suggestions: {result['suggestions']}")
