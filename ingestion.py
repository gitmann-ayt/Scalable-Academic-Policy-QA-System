"""
Module 1: Data Ingestion Pipeline
----------------------------------
Handles PDF loading, text cleaning, and chunking into meaningful segments.
"""

import os
import re
import json
import pdfplumber
from pathlib import Path
from typing import List, Dict


def extract_text_from_pdf(pdf_path: str) -> List[Dict]:
    """
    Extract text from PDF with page tracking.
    Returns list of {page_num, text} dicts.
    """
    pages = []
    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages):
            text = page.extract_text()
            if text:
                pages.append({
                    "page_num": i + 1,
                    "text": text
                })
    print(f"[Ingestion] Extracted {len(pages)} pages from {Path(pdf_path).name}")
    return pages


def clean_text(text: str) -> str:
    """Remove noise: headers, footers, excessive whitespace."""
    # Remove page headers/footers (short lines at top/bottom)
    lines = text.split('\n')
    cleaned = []
    for line in lines:
        line = line.strip()
        # Skip very short lines (likely headers/footers/page numbers)
        if len(line) < 3:
            continue
        # Skip lines that are just numbers (page numbers)
        if re.match(r'^\d+$', line):
            continue
        cleaned.append(line)
    text = ' '.join(cleaned)
    # Normalize whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def detect_section(text: str) -> str:
    """Try to detect section heading from start of text."""
    lines = text.strip().split('. ')
    first = lines[0].strip()
    # If first line looks like a heading (short, possibly capitalized)
    if len(first) < 80 and (first.isupper() or first.istitle()):
        return first
    return "General"


def chunk_text(pages: List[Dict], chunk_size: int = 300, overlap: int = 50) -> List[Dict]:
    """
    Split pages into overlapping word chunks.
    Each chunk carries: chunk_id, page_num, section, text, word_count
    """
    chunks = []
    chunk_id = 0

    for page in pages:
        clean = clean_text(page["text"])
        words = clean.split()

        if not words:
            continue

        start = 0
        while start < len(words):
            end = min(start + chunk_size, len(words))
            chunk_words = words[start:end]
            chunk_text_str = ' '.join(chunk_words)

            section = detect_section(chunk_text_str)

            chunks.append({
                "chunk_id": chunk_id,
                "page_num": page["page_num"],
                "section": section,
                "text": chunk_text_str,
                "word_count": len(chunk_words)
            })
            chunk_id += 1

            # Move forward with overlap
            start += chunk_size - overlap
            if end == len(words):
                break

    print(f"[Ingestion] Created {len(chunks)} chunks (size={chunk_size}, overlap={overlap})")
    return chunks


def save_chunks(chunks: List[Dict], output_path: str):
    """Save chunks to JSON for reuse."""
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(chunks, f, indent=2, ensure_ascii=False)
    print(f"[Ingestion] Saved chunks to {output_path}")


def load_chunks(path: str) -> List[Dict]:
    """Load previously saved chunks."""
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def ingest_pdf(pdf_path: str, chunk_size: int = 300, overlap: int = 50,
               cache_path: str = None) -> List[Dict]:
    """
    Full ingestion pipeline. Uses cache if available.
    """
    if cache_path and os.path.exists(cache_path):
        print(f"[Ingestion] Loading cached chunks from {cache_path}")
        return load_chunks(cache_path)

    pages = extract_text_from_pdf(pdf_path)
    chunks = chunk_text(pages, chunk_size=chunk_size, overlap=overlap)

    if cache_path:
        save_chunks(chunks, cache_path)

    return chunks


def simulate_larger_corpus(chunks: List[Dict], multiplier: int = 3) -> List[Dict]:
    """
    Simulate a larger corpus for scalability tests.
    Duplicates corpus with slightly modified chunk IDs.
    """
    extended = list(chunks)
    base_count = len(chunks)
    for m in range(1, multiplier):
        for c in chunks:
            new_chunk = dict(c)
            new_chunk["chunk_id"] = c["chunk_id"] + base_count * m
            new_chunk["page_num"] = c["page_num"] + 1000 * m  # simulate new pages
            extended.append(new_chunk)
    print(f"[Ingestion] Simulated corpus: {len(extended)} chunks (x{multiplier})")
    return extended


if __name__ == "__main__":
    # Quick test with a dummy text file
    import tempfile

    sample_text = """
    CHAPTER 1: ACADEMIC POLICIES
    The minimum GPA requirement for undergraduate students is 2.0 on a 4.0 scale.
    Students must maintain satisfactory academic progress each semester.
    
    ATTENDANCE POLICY
    Students are required to attend at least 80% of all scheduled classes.
    Failure to meet the attendance requirement may result in grade penalties.
    Students who miss more than 20% of classes may be dropped from the course.
    
    COURSE REPETITION
    A student may repeat a course a maximum of two times.
    The highest grade earned will be used in GPA calculation.
    Students must obtain advisor approval before repeating a course.
    """

    # Write sample to temp PDF-like text
    with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
        f.write(sample_text)
        tmp_path = f.name

    pages = [{"page_num": 1, "text": sample_text}]
    chunks = chunk_text(pages, chunk_size=50, overlap=10)
    for c in chunks:
        print(f"  Chunk {c['chunk_id']} (p{c['page_num']}): {c['text'][:60]}...")
