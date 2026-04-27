"""
Module 5: PageRank Extension
------------------------------
Ranks handbook sections by importance using cross-reference analysis.

Idea:
- Build a directed graph where sections reference each other
  (detected via keyword co-occurrence or explicit cross-references)
- Run PageRank on this graph
- Use PageRank scores to boost retrieval results
- More "central" sections get higher weight in final ranking

This simulates how Google ranks web pages by link importance,
applied here to academic handbook sections.
"""

import re
import numpy as np
import networkx as nx
from typing import List, Dict, Tuple
from collections import defaultdict
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def extract_cross_references(chunks: List[Dict]) -> List[Tuple[int, int]]:
    """
    Detect cross-references between chunks by keyword matching.
    
    Strategy:
    - Extract key terms from each chunk (nouns, policy terms)
    - If chunk B mentions terms prominent in chunk A → A references B
    - Returns list of (from_chunk_id, to_chunk_id) directed edges
    """
    # Keywords that signal a cross-reference
    policy_terms = [
        'gpa', 'grade', 'attendance', 'repeat', 'course', 'credit',
        'semester', 'thesis', 'advisor', 'committee', 'examination',
        'withdrawal', 'probation', 'suspension', 'degree', 'requirement',
        'fee', 'scholarship', 'internship', 'thesis', 'capstone', 'project'
    ]

    # Build term index: term → set of chunk_ids where it appears prominently
    term_to_chunks = defaultdict(set)
    chunk_terms = {}

    for chunk in chunks:
        text_lower = chunk["text"].lower()
        terms = set()
        for term in policy_terms:
            if term in text_lower:
                terms.add(term)
                term_to_chunks[term].add(chunk["chunk_id"])
        chunk_terms[chunk["chunk_id"]] = terms

    # Build edges: if chunks share 2+ policy terms, add directed edge
    # Direction: earlier page → later page (mimics document flow)
    edges = []
    chunk_ids = [c["chunk_id"] for c in chunks]

    for i, ci in enumerate(chunk_ids):
        for j, cj in enumerate(chunk_ids):
            if ci == cj:
                continue
            shared = chunk_terms[ci] & chunk_terms[cj]
            if len(shared) >= 2:
                # Edge from earlier to later chunk (document order)
                if i < j:
                    edges.append((ci, cj))

    return edges


def build_section_graph(chunks: List[Dict]) -> nx.DiGraph:
    """
    Build a directed graph of handbook sections.
    Nodes = chunks, edges = cross-references (term overlap).
    """
    G = nx.DiGraph()

    # Add all nodes
    for chunk in chunks:
        G.add_node(
            chunk["chunk_id"],
            section=chunk.get("section", "Unknown"),
            page=chunk["page_num"],
            text=chunk["text"][:100]
        )

    # Add edges based on cross-references
    edges = extract_cross_references(chunks)
    G.add_edges_from(edges)

    print(f"[PageRank] Graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    return G


def compute_pagerank(G: nx.DiGraph, alpha: float = 0.85,
                     max_iter: int = 100) -> Dict[int, float]:
    """
    Compute PageRank scores for all nodes.

    Args:
        alpha:    Damping factor (0.85 is standard).
        max_iter: Maximum iterations for convergence.

    Returns:
        Dict mapping chunk_id → PageRank score.
    """
    if G.number_of_edges() == 0:
        # No edges: uniform PageRank
        n = G.number_of_nodes()
        return {node: 1.0/n for node in G.nodes()}

    scores = nx.pagerank(G, alpha=alpha, max_iter=max_iter)
    print(f"[PageRank] Computed scores. Max={max(scores.values()):.6f}, Min={min(scores.values()):.6f}")
    return scores


def get_top_sections(scores: Dict[int, float], chunks: List[Dict],
                     top_n: int = 10) -> List[Dict]:
    """Return top-N chunks ranked by PageRank score."""
    chunk_map = {c["chunk_id"]: c for c in chunks}
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_n]
    result = []
    for chunk_id, score in ranked:
        if chunk_id in chunk_map:
            r = dict(chunk_map[chunk_id])
            r["pagerank_score"] = score
            result.append(r)
    return result


def boost_results_with_pagerank(results: List[Dict], scores: Dict[int, float],
                                  alpha: float = 0.3) -> List[Dict]:
    """
    Re-rank retrieval results by combining retrieval score with PageRank.
    
    Final score = (1 - alpha) * retrieval_score + alpha * normalized_pagerank
    """
    if not scores:
        return results

    max_pr = max(scores.values()) if scores else 1.0
    min_pr = min(scores.values()) if scores else 0.0
    pr_range = max_pr - min_pr if max_pr != min_pr else 1.0

    boosted = []
    for r in results:
        cid = r["chunk_id"]
        pr_score = scores.get(cid, min_pr)
        normalized_pr = (pr_score - min_pr) / pr_range

        retrieval_score = r.get("score", 0.0)
        combined = (1 - alpha) * retrieval_score + alpha * normalized_pr

        r_new = dict(r)
        r_new["pagerank_score"] = pr_score
        r_new["combined_score"] = combined
        r_new["original_score"] = retrieval_score
        r_new["score"] = combined
        boosted.append(r_new)

    boosted.sort(key=lambda x: x["combined_score"], reverse=True)
    return boosted


def plot_pagerank_graph(G: nx.DiGraph, scores: Dict[int, float],
                        output_path: str = None, top_n: int = 30):
    """
    Visualize the PageRank graph (top-N nodes by score).
    """
    # Select top-N nodes
    top_nodes = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_n]
    top_ids = {nid for nid, _ in top_nodes}
    subG = G.subgraph(top_ids)

    node_sizes = [scores.get(n, 0) * 50000 + 100 for n in subG.nodes()]
    node_colors = [scores.get(n, 0) for n in subG.nodes()]

    fig, ax = plt.subplots(figsize=(14, 10))
    pos = nx.spring_layout(subG, seed=42, k=2)

    nx.draw_networkx_nodes(subG, pos, node_size=node_sizes,
                           node_color=node_colors, cmap='YlOrRd',
                           alpha=0.85, ax=ax)
    nx.draw_networkx_edges(subG, pos, alpha=0.3, arrows=True,
                           arrowsize=10, ax=ax)

    labels = {}
    for n in subG.nodes():
        section = G.nodes[n].get('section', f'C{n}')
        labels[n] = f"{section[:15]}\n(p{G.nodes[n].get('page', '?')})"
    nx.draw_networkx_labels(subG, pos, labels, font_size=6, ax=ax)

    ax.set_title("PageRank Graph — Handbook Section Importance\n(Node size ∝ PageRank score)",
                 fontsize=13, fontweight='bold')
    ax.axis('off')

    sm = plt.cm.ScalarMappable(cmap='YlOrRd',
                                norm=plt.Normalize(vmin=min(scores.values()),
                                                   vmax=max(scores.values())))
    sm.set_array([])
    plt.colorbar(sm, ax=ax, label='PageRank Score')

    plt.tight_layout()
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"[PageRank] Graph saved to {output_path}")
    else:
        plt.show()

    return fig


class PageRankRanker:
    """
    Convenience wrapper: build graph, compute PageRank, boost results.
    """

    def __init__(self, alpha_damping: float = 0.85, boost_alpha: float = 0.3):
        self.alpha_damping = alpha_damping
        self.boost_alpha = boost_alpha
        self.G = None
        self.scores = {}

    def fit(self, chunks: List[Dict]):
        self.G = build_section_graph(chunks)
        self.scores = compute_pagerank(self.G, alpha=self.alpha_damping)

    def boost(self, results: List[Dict]) -> List[Dict]:
        return boost_results_with_pagerank(results, self.scores, alpha=self.boost_alpha)

    def top_sections(self, chunks: List[Dict], top_n: int = 10) -> List[Dict]:
        return get_top_sections(self.scores, chunks, top_n=top_n)

    def plot(self, output_path: str = None):
        if self.G and self.scores:
            return plot_pagerank_graph(self.G, self.scores, output_path=output_path)


if __name__ == "__main__":
    sample_chunks = [
        {"chunk_id": 0, "page_num": 1, "section": "GPA Policy", "text": "The minimum GPA requirement for all undergraduate students is 2.0. Students on academic probation must improve their GPA each semester.", "word_count": 22},
        {"chunk_id": 1, "page_num": 2, "section": "Attendance", "text": "Students must attend classes. Attendance affects grade and course credit. Missing courses may require course repeat.", "word_count": 16},
        {"chunk_id": 2, "page_num": 3, "section": "Course Repeat", "text": "A student may repeat a course up to two times. GPA is recalculated after course repeat. Advisor must approve repeat.", "word_count": 20},
        {"chunk_id": 3, "page_num": 4, "section": "Degree Requirements", "text": "Degree requirements include minimum credit hours, GPA threshold, thesis completion, and advisor approval.", "word_count": 14},
        {"chunk_id": 4, "page_num": 5, "section": "Fees", "text": "Semester fees must be paid on time. Late fee payment leads to course withdrawal and suspension.", "word_count": 15},
    ]

    ranker = PageRankRanker()
    ranker.fit(sample_chunks)

    top = ranker.top_sections(sample_chunks, top_n=5)
    print("\nTop sections by PageRank:")
    for s in top:
        print(f"  [{s['pagerank_score']:.6f}] {s['section']} (p{s['page_num']})")
