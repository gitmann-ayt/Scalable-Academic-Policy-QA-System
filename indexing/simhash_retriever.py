"""
Module 4: SimHash Retrieval
-----------------------------
Approximate similarity using SimHash fingerprints + Hamming distance.

Key concepts:
- Generate a b-bit fingerprint for each document
- Two similar documents have low Hamming distance (few differing bits)
- Efficient: compare fingerprints instead of full vectors
- Great for near-duplicate detection

SimHash algorithm:
  1. Tokenize text into weighted features (TF-weighted words)
  2. For each feature f with weight w:
     - Hash f to b-bit hash h
     - For each bit i: v[i] += w if h[i]==1, else v[i] -= w
  3. Fingerprint: bit i = 1 if v[i] > 0, else 0
"""

import re
import time
import hashlib
import struct
import numpy as np
from typing import List, Dict, Tuple, Set
from collections import Counter
import pickle


STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
    "in", "is", "it", "its", "of", "on", "or", "that", "the", "to", "was", "were",
    "what", "which", "who", "whom", "when", "where", "why", "how", "with", "about",
    "can", "could", "should", "would", "do", "does", "did", "this", "these", "those",
    "your", "our", "their", "than", "then", "there", "here"
}


def normalize_term(token: str) -> str:
    """Apply a lightweight normalization to reduce inflection mismatches."""
    t = token
    for suffix in ("ization", "ation", "ments", "ment", "ances", "ance", "ingly", "edly", "ing", "edly", "ed", "ies", "es", "s"):
        if len(t) > 5 and t.endswith(suffix):
            if suffix == "ies":
                return t[:-3] + "y"
            return t[:-len(suffix)]
    return t


def extract_terms(text: str) -> List[str]:
    """Tokenize text and remove very common words to keep informative terms."""
    words = re.sub(r'[^\w\s]', ' ', text.lower()).split()
    terms = []
    for w in words:
        if len(w) <= 2 or w in STOPWORDS:
            continue
        terms.append(normalize_term(w))
    return terms


def term_set(text: str) -> Set[str]:
    """Unique term set for lexical overlap scoring."""
    return set(extract_terms(text))


def compute_simhash(text: str, bits: int = 64) -> int:
    """
    Compute SimHash fingerprint for text.

    Args:
        text: Input document text.
        bits: Fingerprint size in bits (64 is standard).

    Returns:
        Integer fingerprint of `bits` bits.
    """
    # Tokenize and compute TF weights with informative features.
    words = extract_terms(text)
    if not words:
        return 0

    # Blend unigrams and bigrams for stronger phrase sensitivity.
    bigrams = [f"{words[i]}_{words[i+1]}" for i in range(len(words) - 1)]
    features = words + bigrams
    word_freq = Counter(features)

    # Accumulator vector
    v = [0.0] * bits

    for word, freq in word_freq.items():
        # Hash word to `bits`-bit integer using MD5
        h = hashlib.md5(word.encode('utf-8')).digest()
        # Convert first 8 bytes to 64-bit integer
        word_hash = struct.unpack('>Q', h[:8])[0]

        weight = freq  # TF weight

        # Update accumulator based on each bit of the hash
        for i in range(bits):
            bit = (word_hash >> i) & 1
            if bit:
                v[i] += weight
            else:
                v[i] -= weight

    # Build fingerprint: bit i = 1 if v[i] > 0
    fingerprint = 0
    for i in range(bits):
        if v[i] > 0:
            fingerprint |= (1 << i)

    return fingerprint


def hamming_distance(h1: int, h2: int, bits: int = 64) -> int:
    """
    Compute Hamming distance between two integer fingerprints.
    Uses bit manipulation: XOR gives differing bits, popcount counts them.
    """
    xor = h1 ^ h2
    # Count set bits (popcount)
    distance = bin(xor).count('1')
    return distance


def hamming_similarity(h1: int, h2: int, bits: int = 64) -> float:
    """Convert Hamming distance to similarity in [0, 1]."""
    dist = hamming_distance(h1, h2, bits)
    return 1.0 - (dist / bits)


class SimHashRetriever:
    """
    Retriever using SimHash fingerprints + Hamming distance.
    Approximate method — near-duplicate detection focused.
    """

    def __init__(self, bits: int = 64, hamming_threshold: int = 10):
        """
        Args:
            bits:               Fingerprint bit-length (32, 64, 128).
            hamming_threshold:  Max Hamming distance to consider as candidate.
                                Lower = stricter matching.
        """
        self.bits = bits
        self.hamming_threshold = hamming_threshold
        self.chunks = []
        self.fingerprints = []
        self.chunk_term_sets = []
        self.build_time = 0.0

    def build_index(self, chunks: List[Dict]) -> float:
        """
        Compute SimHash fingerprints for all chunks.
        Returns build time in seconds.
        """
        self.chunks = chunks
        self.fingerprints = []
        self.chunk_term_sets = []

        start = time.time()
        for chunk in chunks:
            fp = compute_simhash(chunk["text"], bits=self.bits)
            self.fingerprints.append(fp)
            self.chunk_term_sets.append(term_set(chunk["text"]))
        self.build_time = time.time() - start

        print(f"[SimHash] Index built in {self.build_time:.3f}s for {len(chunks)} chunks")
        print(f"[SimHash] bits={self.bits}, hamming_threshold={self.hamming_threshold}")
        return self.build_time

    def query(self, question: str, top_k: int = 5) -> Tuple[List[Dict], float]:
        """
        Retrieve top-k chunks using SimHash + Hamming distance.
        Returns (results, query_time).
        """
        if not self.fingerprints:
            raise RuntimeError("Index not built. Call build_index() first.")

        start = time.time()

        q_fp = compute_simhash(question, bits=self.bits)
        q_terms = term_set(question)

        # Compute Hamming distances to all chunks
        scored = []
        for i, fp in enumerate(self.fingerprints):
            dist = hamming_distance(q_fp, fp, self.bits)
            sim = hamming_similarity(q_fp, fp, self.bits)
            if dist <= self.hamming_threshold:
                overlap = 0.0
                if q_terms:
                    overlap = len(q_terms & self.chunk_term_sets[i]) / len(q_terms)
                combined = 0.75 * sim + 0.25 * overlap
                scored.append((combined, sim, overlap, dist, self.chunks[i]))

        query_time = time.time() - start

        # Sort by similarity descending
        scored.sort(key=lambda x: x[0], reverse=True)

        results = []
        for combined, sim, overlap, dist, chunk in scored[:top_k]:
            r = dict(chunk)
            r["score"] = float(combined)
            r["simhash_score"] = float(sim)
            r["lexical_overlap"] = float(overlap)
            r["hamming_dist"] = dist
            r["method"] = "SimHash"
            results.append(r)

        return results, query_time

    def query_all(self, question: str, top_k: int = 5) -> Tuple[List[Dict], float]:
        """
        Query without threshold filter — returns top-k by Hamming similarity
        regardless of threshold. Useful when strict threshold gives no results.
        """
        if not self.fingerprints:
            raise RuntimeError("Index not built. Call build_index() first.")

        start = time.time()
        q_fp = compute_simhash(question, bits=self.bits)
        q_terms = term_set(question)

        scored = []
        for i, fp in enumerate(self.fingerprints):
            dist = hamming_distance(q_fp, fp, self.bits)
            sim = hamming_similarity(q_fp, fp, self.bits)
            overlap = 0.0
            if q_terms:
                overlap = len(q_terms & self.chunk_term_sets[i]) / len(q_terms)
            combined = 0.75 * sim + 0.25 * overlap
            scored.append((combined, sim, overlap, dist, self.chunks[i]))

        query_time = time.time() - start
        scored.sort(key=lambda x: x[0], reverse=True)

        results = []
        for combined, sim, overlap, dist, chunk in scored[:top_k]:
            r = dict(chunk)
            r["score"] = float(combined)
            r["simhash_score"] = float(sim)
            r["lexical_overlap"] = float(overlap)
            r["hamming_dist"] = dist
            r["method"] = "SimHash"
            results.append(r)

        return results, query_time

    def get_memory_usage(self) -> float:
        """Memory usage in MB for fingerprints."""
        bytes_per_fp = self.bits // 8
        return (bytes_per_fp * len(self.fingerprints)) / (1024 * 1024)

    def save(self, path: str):
        with open(path, 'wb') as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: str) -> 'SimHashRetriever':
        with open(path, 'rb') as f:
            return pickle.load(f)


if __name__ == "__main__":
    sample_chunks = [
        {"chunk_id": 0, "page_num": 1, "section": "GPA", "text": "The minimum GPA requirement for undergraduate students is 2.0 on a 4.0 scale.", "word_count": 15},
        {"chunk_id": 1, "page_num": 2, "section": "Attendance", "text": "Students must attend at least 80 percent of all scheduled classes or face penalties.", "word_count": 14},
        {"chunk_id": 2, "page_num": 3, "section": "Repetition", "text": "A student may repeat a course maximum two times with advisor approval required.", "word_count": 13},
        {"chunk_id": 3, "page_num": 4, "section": "Fees", "text": "Tuition fees must be paid before semester begins, late payment incurs a fine.", "word_count": 13},
    ]

    retriever = SimHashRetriever(bits=64, hamming_threshold=32)
    retriever.build_index(sample_chunks)

    results, t = retriever.query_all("What is the attendance policy for students?", top_k=3)
    print(f"\nQuery time: {t*1000:.2f}ms | {len(results)} results")
    for r in results:
        print(f"  Sim={r['score']:.4f} | Hamming={r['hamming_dist']} | {r['text'][:70]}")
