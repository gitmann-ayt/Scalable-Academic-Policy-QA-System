"""
Module 7: Answer Generation via Google Gemini API
---------------------------------------------------
Uses Gemini 1.5 Flash (free tier) to generate grounded answers.

Free tier: 15 requests/minute, 1500/day — no card needed.
Get key at: aistudio.google.com
"""

import os
from typing import List, Dict, Optional
from dotenv import load_dotenv

load_dotenv()

import google.generativeai as genai


def format_context(chunks: List[Dict], max_chunks: int = 5) -> str:
    """Format retrieved chunks into a clean context block for the prompt."""
    context_parts = []
    for i, chunk in enumerate(chunks[:max_chunks]):
        page = chunk.get("page_num", "?")
        section = chunk.get("section", "Unknown Section")
        text = chunk["text"]
        context_parts.append(
            f"[Source {i+1} | Page {page} | Section: {section}]\n{text}"
        )
    return "\n\n---\n\n".join(context_parts)


def generate_answer(
    question: str,
    chunks: List[Dict],
    api_key: Optional[str] = None,
    model: str = "gemini-2.5-flash-lite",
    max_tokens: int = 600,
    method_used: str = "TF-IDF"
) -> Dict:
    """
    Generate an answer using Gemini 1.5 Flash based on retrieved chunks.
    Falls back to extractive answer if no API key or on any error.
    """
    if not chunks:
        return {
            "answer": "I couldn't find relevant information in the handbook for your query. Please try rephrasing.",
            "sources": [],
            "method": method_used,
            "num_chunks_used": 0
        }

    # Load key from argument, then .env, then environment
    key = api_key or os.environ.get("GEMINI_API_KEY", "")

    if not key:
        fallback = extractive_answer(question, chunks)
        return {
            "answer": f"[Extractive Answer — no API key found in .env]\n\n{fallback}",
            "sources": _build_sources(chunks, method_used),
            "method": method_used,
            "num_chunks_used": len(chunks[:3])
        }

    try:
        genai.configure(api_key=key)
        gemini_model = genai.GenerativeModel(model)

        context = format_context(chunks, max_chunks=5)

        prompt = f"""You are an academic policy assistant for NUST SEECS university.
Answer the student's question using ONLY the handbook excerpts provided below.

Rules:
1. Answer ONLY using information from the provided context.
2. If the answer is not in the context, say "This information is not found in the provided handbook sections."
3. Be concise and precise.
4. Mention which page/section your answer comes from.
5. Do NOT use your general knowledge — only the context.
6. Use bullet points if the answer has multiple parts.

--- HANDBOOK EXCERPTS ---
{context}
--- END OF EXCERPTS ---

Student Question: {question}

Answer:"""

        response = gemini_model.generate_content(
            prompt,
            generation_config=genai.types.GenerationConfig(
                max_output_tokens=max_tokens,
                temperature=0.2
            )
        )

        answer_text = response.text

        return {
            "answer": answer_text,
            "sources": _build_sources(chunks, method_used),
            "method": method_used,
            "num_chunks_used": len(chunks[:5])
        }

    except Exception as e:
        err = str(e).lower()
        if "api key" in err or "api_key" in err or "invalid" in err:
            msg = "⚠️ Invalid Gemini API key. Check your .env file.\nGet a free key at: aistudio.google.com"
        elif "quota" in err or "rate" in err or "429" in err:
            msg = "⚠️ Rate limit reached. Wait a moment and try again."
        else:
            msg = f"⚠️ Gemini error: {str(e)[:100]}"

        fallback = extractive_answer(question, chunks)
        return {
            "answer": f"{msg}\n\n[Extractive Fallback]\n\n{fallback}",
            "sources": _build_sources(chunks, method_used),
            "method": method_used,
            "num_chunks_used": len(chunks[:3])
        }


def _build_sources(chunks: List[Dict], method_used: str) -> List[Dict]:
    """Helper to build source list from chunks."""
    return [
        {
            "page": c.get("page_num", "?"),
            "section": c.get("section", "Unknown"),
            "preview": c["text"][:120] + "..." if len(c["text"]) > 120 else c["text"],
            "score": c.get("score", 0.0),
            "method": c.get("method", method_used)
        }
        for c in chunks[:5]
    ]


def extractive_answer(question: str, chunks: List[Dict], top_sentences: int = 3) -> str:
    """
    Fallback: return most relevant sentences using TF-IDF scoring.
    Works with zero API key.
    """
    import re
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    all_sentences, sentence_sources = [], []

    for chunk in chunks[:3]:
        for sent in re.split(r'[.!?]+', chunk["text"]):
            sent = sent.strip()
            if len(sent.split()) >= 5:
                all_sentences.append(sent)
                sentence_sources.append(f"Page {chunk.get('page_num', '?')}")

    if not all_sentences:
        return chunks[0]["text"][:400] if chunks else "No answer found."

    try:
        vectorizer = TfidfVectorizer(stop_words='english')
        tfidf = vectorizer.fit_transform([question] + all_sentences)
        scores = cosine_similarity(tfidf[0:1], tfidf[1:]).flatten()
        top_idx = scores.argsort()[::-1][:top_sentences]
        return "\n".join(
            f"• {all_sentences[i]} ({sentence_sources[i]})"
            for i in sorted(top_idx)
        )
    except Exception:
        return chunks[0]["text"][:400]


if __name__ == "__main__":
    sample_chunks = [
        {"chunk_id": 0, "page_num": 5, "section": "GPA Policy",
         "text": "The minimum GPA requirement for undergraduate students is 2.0 on a 4.0 scale.",
         "score": 0.92, "method": "TF-IDF"},
    ]
    print("Testing extractive fallback:")
    print(extractive_answer("What is the minimum GPA?", sample_chunks))
