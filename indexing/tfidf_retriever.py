"""
Module 2: TF-IDF Baseline Retrieval
--------------------------------------
Exact (non-approximate) similarity using TF-IDF vectors + cosine similarity.
This is the baseline against which LSH methods are compared.
"""

import time
import numpy as np
from typing import List, Dict, Tuple
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import pickle


class TFIDFRetriever:
    """
    Baseline retriever using TF-IDF + cosine similarity.
    Exact method — no approximation.
    """

    def __init__(self, max_features: int = 10000, ngram_range: Tuple = (1, 2)):
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            stop_words='english',
            sublinear_tf=True
        )
        self.tfidf_matrix = None
        self.chunks = []
        self.build_time = 0.0

    def build_index(self, chunks: List[Dict]) -> float:
        """
        Build TF-IDF matrix for all chunks.
        Returns build time in seconds.
        """
        self.chunks = chunks
        texts = [c["text"] for c in chunks]

        start = time.time()
        self.tfidf_matrix = self.vectorizer.fit_transform(texts)
        self.build_time = time.time() - start

        print(f"[TF-IDF] Index built in {self.build_time:.3f}s")
        print(f"[TF-IDF] Matrix shape: {self.tfidf_matrix.shape}")
        return self.build_time

    def query(self, question: str, top_k: int = 5) -> Tuple[List[Dict], float]:
        """
        Retrieve top-k chunks for a query.
        Returns (results, query_time).
        Each result: chunk dict + 'score' key added.
        """
        if self.tfidf_matrix is None:
            raise RuntimeError("Index not built. Call build_index() first.")

        start = time.time()
        q_vec = self.vectorizer.transform([question])
        scores = cosine_similarity(q_vec, self.tfidf_matrix).flatten()
        top_indices = np.argsort(scores)[::-1][:top_k]
        query_time = time.time() - start

        results = []
        for idx in top_indices:
            if scores[idx] > 0:
                result = dict(self.chunks[idx])
                result["score"] = float(scores[idx])
                result["method"] = "TF-IDF"
                results.append(result)

        return results, query_time

    def get_memory_usage(self) -> float:
        """Approximate memory usage in MB."""
        if self.tfidf_matrix is None:
            return 0.0
        # Sparse matrix memory
        nbytes = (self.tfidf_matrix.data.nbytes +
                  self.tfidf_matrix.indices.nbytes +
                  self.tfidf_matrix.indptr.nbytes)
        return nbytes / (1024 * 1024)

    def save(self, path: str):
        with open(path, 'wb') as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: str) -> 'TFIDFRetriever':
        with open(path, 'rb') as f:
            return pickle.load(f)


if __name__ == "__main__":
    # Quick test
    sample_chunks = [
        {"chunk_id": 0, "page_num": 1, "section": "GPA", "text": "The minimum GPA requirement for undergraduate students is 2.0 on a 4.0 scale.", "word_count": 15},
        {"chunk_id": 1, "page_num": 2, "section": "Attendance", "text": "Students must attend at least 80 percent of all classes. Missing more classes leads to penalties.", "word_count": 16},
        {"chunk_id": 2, "page_num": 3, "section": "Repetition", "text": "A student may repeat a course a maximum of two times with advisor approval.", "word_count": 14},
        {"chunk_id": 3, "page_num": 4, "section": "Fees", "text": "Tuition fees must be paid before the semester begins. Late payment incurs a fine.", "word_count": 14},
    ]

    retriever = TFIDFRetriever()
    retriever.build_index(sample_chunks)

    results, t = retriever.query("What is the minimum GPA?", top_k=3)
    print(f"\nQuery time: {t*1000:.2f}ms")
    for r in results:
        print(f"  Score={r['score']:.4f} | {r['text'][:70]}")
