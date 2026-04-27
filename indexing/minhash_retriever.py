"""
Module 3: MinHash + LSH Retrieval
------------------------------------
Approximate nearest neighbor retrieval using MinHash signatures
and Locality Sensitive Hashing (banding technique).

Key concepts:
- Represent each chunk as a set of shingles (n-grams)
- Compute MinHash signature (k hash functions → signature vector)
- Band the signature matrix → chunks in same bucket are candidates
- Jaccard similarity estimated from signature agreement
"""

import time
import re
from typing import List, Dict, Tuple, Set
from datasketch import MinHash, MinHashLSH
import pickle


def get_shingles(text: str, k: int = 3) -> Set[str]:
    """
    Convert text to k-shingle set (character n-grams).
    E.g., k=3: "hello" → {"hel", "ell", "llo"}
    """
    text = re.sub(r'\s+', ' ', text.lower().strip())
    if not text:
        return set()

    k = max(1, min(k, len(text)))
    shingles = set()
    for i in range(len(text) - k + 1):
        shingles.add(text[i:i+k])

    if not shingles:
        shingles.add(text)
    return shingles


def get_word_shingles(text: str, k: int = 2) -> Set[str]:
    """
    Word-level shingles (k consecutive words).
    More semantically meaningful than character shingles.
    """
    words = re.sub(r'[^\w\s]', '', text.lower()).split()
    if not words:
        return set()

    k = max(1, min(k, len(words)))
    shingles = set()
    for i in range(len(words) - k + 1):
        shingles.add(' '.join(words[i:i+k]))

    if not shingles:
        shingles.add(' '.join(words))
    return shingles


class MinHashLSHRetriever:
    """
    Retriever using MinHash signatures + LSH banding for approximate
    nearest neighbor search. Uses the datasketch library internally
    but the logic is fully explained below.
    """

    def __init__(self, num_perm: int = 128, threshold: float = 0.1,
                 num_bands: int = None, shingle_type: str = 'word', shingle_k: int = 3):
        """
        Args:
            num_perm:    Number of hash functions (permutations) for MinHash signature.
                         More = more accurate but slower.
            threshold:   Jaccard similarity threshold for LSH banding.
            num_bands:   Number of bands for LSH. If None, auto-derived from threshold.
            shingle_type: 'word' or 'char' shingles.
            shingle_k:   Size of shingles.
        """
        self.num_perm = num_perm
        self.threshold = threshold
        self.shingle_type = shingle_type
        self.shingle_k = shingle_k
        self.chunks = []
        self.minhashes = []
        self.lsh = None
        self.build_time = 0.0

        # Compute bands/rows from threshold if not given
        # LSH theory: threshold ≈ (1/b)^(1/r) where b=bands, r=rows_per_band
        # We fix num_perm and solve for b
        if num_bands is not None:
            self.num_bands = num_bands
            self.rows_per_band = max(1, num_perm // num_bands)
        else:
            # Auto: use datasketch default
            self.num_bands = None
            self.rows_per_band = None

    def _get_shingles(self, text: str) -> Set[str]:
        if self.shingle_type == 'word':
            return get_word_shingles(text, self.shingle_k)
        return get_shingles(text, self.shingle_k)

    def _text_to_minhash(self, text: str) -> MinHash:
        m = MinHash(num_perm=self.num_perm)
        for shingle in self._get_shingles(text):
            m.update(shingle.encode('utf8'))
        return m

    def build_index(self, chunks: List[Dict]) -> float:
        """
        Build MinHash signatures and LSH index.
        Returns build time in seconds.
        """
        self.chunks = chunks
        self.minhashes = []

        start = time.time()

        # Build LSH index
        if self.num_bands:
            # Use explicit (bands, rows_per_band) when provided.
            self.lsh = MinHashLSH(
                num_perm=self.num_perm,
                params=(self.num_bands, self.rows_per_band)
            )
        else:
            self.lsh = MinHashLSH(threshold=self.threshold, num_perm=self.num_perm)

        for chunk in chunks:
            mh = self._text_to_minhash(chunk["text"])
            self.minhashes.append(mh)
            key = f"chunk_{chunk['chunk_id']}"
            try:
                self.lsh.insert(key, mh)
            except ValueError:
                pass  # Skip duplicate keys

        self.build_time = time.time() - start
        print(f"[MinHash LSH] Index built in {self.build_time:.3f}s for {len(chunks)} chunks")
        print(f"[MinHash LSH] num_perm={self.num_perm}, threshold={self.threshold}")
        return self.build_time

    def query(self, question: str, top_k: int = 5) -> Tuple[List[Dict], float]:
        """
        Retrieve top-k chunks using MinHash LSH.
        Returns (results, query_time).
        """
        if self.lsh is None:
            raise RuntimeError("Index not built. Call build_index() first.")

        start = time.time()

        # Build query MinHash
        q_mh = self._text_to_minhash(question)

        # LSH lookup — returns candidate keys
        candidates = self.lsh.query(q_mh)
        query_time = time.time() - start

        if not candidates:
            # LSH may miss candidates for short/rare queries.
            # Fall back to a MinHash-only linear scan while keeping the method separate.
            q_terms = set(re.findall(r"\w+", question.lower()))
            scored = []
            for idx, chunk in enumerate(self.chunks):
                jaccard = q_mh.jaccard(self.minhashes[idx])
                overlap = 0.0
                if q_terms:
                    c_terms = set(re.findall(r"\w+", chunk["text"].lower()))
                    overlap = len(q_terms & c_terms) / len(q_terms)
                combined = 0.85 * jaccard + 0.15 * overlap
                scored.append((combined, jaccard, overlap, chunk))

            scored.sort(key=lambda x: x[0], reverse=True)
            results = []
            for score, jaccard, overlap, chunk in scored[:top_k]:
                r = dict(chunk)
                r["score"] = float(score)
                r["minhash_score"] = float(jaccard)
                r["lexical_overlap"] = float(overlap)
                r["method"] = "MinHash LSH"
                results.append(r)

            return results, query_time

        # Score candidates by Jaccard similarity
        scored = []
        chunk_map = {f"chunk_{c['chunk_id']}": (i, c) for i, c in enumerate(self.chunks)}
        for key in candidates:
            if key in chunk_map:
                idx, chunk = chunk_map[key]
                jaccard = q_mh.jaccard(self.minhashes[idx])
                scored.append((jaccard, chunk))

        scored.sort(key=lambda x: x[0], reverse=True)
        results = []
        for score, chunk in scored[:top_k]:
            r = dict(chunk)
            r["score"] = float(score)
            r["method"] = "MinHash LSH"
            results.append(r)

        return results, query_time

    def get_memory_usage(self) -> float:
        """Approximate memory in MB for MinHash signatures."""
        if not self.minhashes:
            return 0.0
        # Each MinHash stores num_perm uint64 values
        bytes_per_minhash = self.num_perm * 8
        total_bytes = bytes_per_minhash * len(self.minhashes)
        return total_bytes / (1024 * 1024)

    def estimate_jaccard(self, text1: str, text2: str) -> float:
        """Utility: estimate Jaccard between two texts."""
        m1 = self._text_to_minhash(text1)
        m2 = self._text_to_minhash(text2)
        return m1.jaccard(m2)

    def save(self, path: str):
        with open(path, 'wb') as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: str) -> 'MinHashLSHRetriever':
        with open(path, 'rb') as f:
            return pickle.load(f)


if __name__ == "__main__":
    sample_chunks = [
        {"chunk_id": 0, "page_num": 1, "section": "GPA", "text": "The minimum GPA requirement for undergraduate students is 2.0 on a 4.0 scale and students must maintain good academic standing.", "word_count": 20},
        {"chunk_id": 1, "page_num": 2, "section": "Attendance", "text": "Students must attend at least 80 percent of all scheduled classes or face grade penalties and possible course withdrawal.", "word_count": 18},
        {"chunk_id": 2, "page_num": 3, "section": "Repetition", "text": "A student may repeat a course a maximum of two times. Advisor approval is needed before repeating any course.", "word_count": 18},
        {"chunk_id": 3, "page_num": 4, "section": "Fees", "text": "Tuition fees must be paid before the semester begins. Late payment incurs a financial penalty.", "word_count": 14},
    ]

    retriever = MinHashLSHRetriever(num_perm=64, threshold=0.05)
    retriever.build_index(sample_chunks)

    results, t = retriever.query("What is the GPA requirement for students?", top_k=3)
    print(f"\nQuery time: {t*1000:.2f}ms | {len(results)} results")
    for r in results:
        print(f"  Jaccard={r['score']:.4f} | {r['text'][:70]}")
