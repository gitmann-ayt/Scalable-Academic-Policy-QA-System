# Scalable Academic Policy QA System

Big Data Analytics project for handbook question answering using exact and approximate retrieval.

## Implemented Pipeline

1. Ingestion: PDF text extraction, cleaning, and chunking.
2. Retrieval methods:
      - TF-IDF baseline (exact)
      - MinHash + LSH (approximate)
      - SimHash + Hamming distance (approximate)
3. Optional reranking: PageRank boost.
4. Optional extension: Frequent Itemset Mining.
5. Answer generation:
      - Groq API when key is present
      - Extractive fallback when key is missing

## ChromaDB Integration

- Stores uploaded document registry by document hash.
- Stores chunk text + metadata + TF-IDF vectors in persistent ChromaDB.
- Prevents duplicate ingestion for already saved documents.
- Shows list of already stored documents in the Streamlit sidebar.

## Roadmap Folder Structure

```
Scalable-Academic-Policy-QA-System/
|-- data/
|   |-- handbooks/
|       |-- Revised-Undergraduate-Handbook.pdf
|       |-- Revised-Postgraduate-Handbook-2025.pdf
|-- preprocessing/
|   |-- ingestion.py
|-- indexing/
|   |-- tfidf_retriever.py
|   |-- minhash_retriever.py
|   |-- simhash_retriever.py
|-- retrieval/
|   |-- pipeline.py
|-- evaluation/
|   |-- experiments.py
|   |-- evaluation.py
|-- ui/
|   |-- app.py
|-- utils/
|   |-- answer_generator.py
|   |-- pagerank_ranker.py
|   |-- frequent_itemsets.py
|   |-- vector_store.py
|-- outputs/
|   |-- experiments/
|-- main.py
|-- requirements.txt
|-- README.md
```

## Setup

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Create .env from env.example and set Groq API key:

```bash
GROQ_API_KEY=your_api_key_here
GROQ_MODEL=gpt120oss
```

3. Run the application:

```bash
streamlit run main.py
```

## Experiments

From the Experiments tab, run all three required analyses:

1. Exact vs approximate comparison (precision, latency, memory)
2. Parameter sensitivity (MinHash and SimHash parameters)
3. Scalability (corpus-size multipliers)

Output plots are saved in outputs/experiments.

## Evaluation (Phase 10)

- Use evaluation/evaluation.py to generate a 10-15 query manual scoring sheet.
- Sheet path: outputs/evaluation/manual_evaluation_sheet.csv
- Manual columns: correctness and relevance (1-5).
- Use summarize_manual_sheet to compute final averages for report.
