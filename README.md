# 🎓 Academic Policy QA System
### Big Data Analysis Project — NUST SEECS

A scalable Question-Answering system over the UG/PG Handbooks using LSH-based retrieval and Claude AI.

---

## 📁 Project Structure

```
academic_qa/
├── app.py                    ← Streamlit web interface (main entry point)
├── requirements.txt          ← Python dependencies
├── .env.example              ← API key template
├── src/
│   ├── ingestion.py          ← PDF extraction + chunking
│   ├── tfidf_retriever.py    ← TF-IDF baseline (exact)
│   ├── minhash_retriever.py  ← MinHash + LSH (approximate)
│   ├── simhash_retriever.py  ← SimHash + Hamming distance
│   ├── pagerank_ranker.py    ← PageRank extension
│   ├── frequent_itemsets.py  ← Frequent Itemset Mining extension
│   ├── answer_generator.py   ← OpenAI GPT answer generation
│   ├── pipeline.py           ← Orchestrator tying all modules
│   └── experiments.py        ← All 3 required experiments
└── outputs/
    └── experiments/          ← Generated graphs saved here
```

---

## ⚡ Quick Start

### Step 1: Install dependencies
```bash
cd academic_qa
pip install -r requirements.txt
```

### Step 2: Set your API key
```bash
cp .env.example .env
# Edit .env and add your OpenAI API key (free at platform.openai.com)
```

### Step 3: Download the handbook
Go to: https://seecs.nust.edu.pk/downloads/student-handbooks/
Download the UG Handbook PDF.

### Step 4: Run the app
```bash
streamlit run app.py
```

### Step 5: In the browser
1. Upload the handbook PDF in the sidebar
2. Adjust chunk size and retrieval parameters
3. Click **Build Index**
4. Ask questions in the Query tab!

---

## 🧪 Running Experiments

Once the index is built, go to the **Experiments** tab and click **Run All Experiments**.

This generates 3 plots:
- `outputs/experiments/exp1_method_comparison.png`
- `outputs/experiments/exp2_parameter_sensitivity.png`  
- `outputs/experiments/exp3_scalability.png`

---

## 🏗️ System Architecture

```
PDF → [Ingestion] → Chunks
                        ↓
              ┌─────────┬─────────┐
           TF-IDF   MinHash   SimHash
              └─────────┴─────────┘
                        ↓
                  [PageRank Boost]
                        ↓
               Top-k Ranked Chunks
                        ↓
                  [OpenAI GPT API]
                        ↓
                 Grounded Answer
```

---

## 📊 Key Algorithms

| Module | Algorithm | Type |
|--------|-----------|------|
| TF-IDF | Cosine similarity on TF-IDF vectors | Exact |
| MinHash | MinHash signatures + LSH banding | Approximate |
| SimHash | b-bit fingerprints + Hamming distance | Approximate |
| PageRank | NetworkX PageRank on cross-reference graph | Extension |
| FIM | Apriori algorithm on policy term transactions | Extension |

---

## 🔑 API Key

Get a FREE OpenAI API key at: https://platform.openai.com/api-keys

Without an API key the system still works — it falls back to extractive answers automatically.

---

## 👥 Dependencies

- `openai` — OpenAI GPT API (free tier, gpt-3.5-turbo)
- `datasketch` — MinHash + LSH
- `scikit-learn` — TF-IDF
- `networkx` — PageRank
- `mlxtend` — Apriori/FIM
- `pdfplumber` — PDF extraction
- `streamlit` — Web UI
- `plotly` — Interactive charts

### Step 2: Set your Gemini API key
Create a `.env` file in the root directory with the following content:

```
GEMINI_API_KEY=your_api_key_here
```

Replace `your_api_key_here` with your actual Gemini API key.
