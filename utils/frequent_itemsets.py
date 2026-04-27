"""
Module 6: Frequent Itemset Mining Extension
---------------------------------------------
Identifies common query patterns and frequently co-occurring policy topics.

Applications:
1. Query Pattern Mining: Find which policy terms appear together frequently
   in the handbook (e.g., {GPA, probation, suspension} often co-occur)
2. Query Suggestion: Based on logged queries, suggest related questions
3. Topic Clustering: Group chunks by dominant topic patterns

Uses the Apriori algorithm (via mlxtend library).
"""

import re
import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Set
from collections import Counter, defaultdict
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

try:
    from mlxtend.frequent_patterns import apriori, association_rules
    from mlxtend.preprocessing import TransactionEncoder
    MLXTEND_AVAILABLE = True
except ImportError:
    MLXTEND_AVAILABLE = False
    print("[FIM] mlxtend not installed. Using manual implementation.")


# ─── Policy vocabulary ────────────────────────────────────────────────────────

POLICY_TERMS = [
    'gpa', 'grade', 'attendance', 'repeat', 'course', 'credit', 'semester',
    'thesis', 'advisor', 'examination', 'withdrawal', 'probation', 'suspension',
    'degree', 'requirement', 'fee', 'scholarship', 'internship', 'capstone',
    'project', 'marks', 'pass', 'fail', 'minimum', 'maximum', 'policy',
    'student', 'academic', 'registration', 'deadline', 'elective', 'core'
]


def extract_terms_from_text(text: str) -> List[str]:
    """Extract policy-relevant terms from a text chunk."""
    text_lower = text.lower()
    found = [term for term in POLICY_TERMS if term in text_lower]
    return found


def build_transaction_matrix(chunks: List[Dict]) -> Tuple[pd.DataFrame, List[str]]:
    """
    Build a boolean transaction matrix for Apriori.
    Rows = chunks, Columns = policy terms, Values = 0/1 presence.
    """
    transactions = []
    for chunk in chunks:
        terms = extract_terms_from_text(chunk["text"])
        transactions.append(terms)

    if MLXTEND_AVAILABLE:
        te = TransactionEncoder()
        te_array = te.fit(transactions).transform(transactions)
        df = pd.DataFrame(te_array, columns=te.columns_)
        return df, te.columns_
    else:
        # Manual fallback
        all_terms = sorted(set(t for trans in transactions for t in trans))
        matrix = []
        for trans in transactions:
            row = {term: (term in trans) for term in all_terms}
            matrix.append(row)
        df = pd.DataFrame(matrix)
        return df, list(df.columns)


def run_apriori(df: pd.DataFrame, min_support: float = 0.1) -> pd.DataFrame:
    """
    Run Apriori algorithm to find frequent itemsets.
    min_support: fraction of chunks where itemset appears.
    """
    if MLXTEND_AVAILABLE:
        frequent = apriori(df, min_support=min_support, use_colnames=True)
        frequent = frequent.sort_values('support', ascending=False)
        print(f"[FIM] Found {len(frequent)} frequent itemsets (min_support={min_support})")
        return frequent
    else:
        # Manual Apriori (1-itemsets only as fallback)
        n = len(df)
        results = []
        for col in df.columns:
            sup = df[col].sum() / n
            if sup >= min_support:
                results.append({'support': sup, 'itemsets': frozenset([col])})
        frequent = pd.DataFrame(results).sort_values('support', ascending=False)
        print(f"[FIM] Found {len(frequent)} frequent 1-itemsets (manual fallback)")
        return frequent


def get_association_rules_df(frequent: pd.DataFrame,
                              metric: str = "confidence",
                              min_threshold: float = 0.5) -> pd.DataFrame:
    """Extract association rules from frequent itemsets."""
    if not MLXTEND_AVAILABLE or len(frequent) == 0:
        return pd.DataFrame()

    try:
        rules = association_rules(frequent, metric=metric, min_threshold=min_threshold)
        rules = rules.sort_values('lift', ascending=False)
        print(f"[FIM] Found {len(rules)} association rules")
        return rules
    except Exception as e:
        print(f"[FIM] Could not compute association rules: {e}")
        return pd.DataFrame()


def get_query_suggestions(query: str, rules: pd.DataFrame,
                           top_n: int = 3) -> List[str]:
    """
    Given a user query, suggest related policy topics based on association rules.
    """
    if rules is None or len(rules) == 0:
        return []

    query_terms = set(extract_terms_from_text(query))
    suggestions = []

    for _, rule in rules.iterrows():
        antecedent = set(rule['antecedents'])
        consequent = set(rule['consequents'])
        if antecedent & query_terms:
            new_terms = consequent - query_terms
            if new_terms:
                suggestions.append((rule['confidence'], list(new_terms)))

    suggestions.sort(key=lambda x: x[0], reverse=True)
    result = []
    seen = set()
    for conf, terms in suggestions[:top_n]:
        key = tuple(sorted(terms))
        if key not in seen:
            seen.add(key)
            result.append(f"Also related: {', '.join(terms)}")
    return result


def plot_frequent_itemsets(frequent: pd.DataFrame, output_path: str = None,
                            top_n: int = 20):
    """Bar chart of top frequent itemsets."""
    if frequent is None or len(frequent) == 0:
        print("[FIM] No frequent itemsets to plot.")
        return None

    top = frequent.head(top_n).copy()
    top['label'] = top['itemsets'].apply(lambda x: ', '.join(sorted(x)))

    fig, ax = plt.subplots(figsize=(12, 6))
    bars = ax.barh(top['label'][::-1], top['support'][::-1],
                   color='steelblue', edgecolor='navy', alpha=0.8)

    ax.set_xlabel('Support (fraction of chunks)', fontsize=11)
    ax.set_title('Top Frequent Policy Term Co-occurrences\n(Apriori Algorithm)',
                 fontsize=13, fontweight='bold')
    ax.set_xlim(0, 1)

    for bar, val in zip(bars, top['support'][::-1]):
        ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2,
                f'{val:.2f}', va='center', fontsize=8)

    plt.tight_layout()
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"[FIM] Plot saved to {output_path}")
    return fig


def plot_association_rules(rules: pd.DataFrame, output_path: str = None, top_n: int = 15):
    """Scatter plot of association rules: support vs confidence, sized by lift."""
    if rules is None or len(rules) == 0:
        print("[FIM] No rules to plot.")
        return None

    top = rules.head(top_n)
    fig, ax = plt.subplots(figsize=(10, 7))

    scatter = ax.scatter(top['support'], top['confidence'],
                         s=top['lift'] * 100, alpha=0.7,
                         c=top['lift'], cmap='plasma', edgecolors='k', linewidths=0.5)

    for _, row in top.iterrows():
        label = f"{', '.join(row['antecedents'])} → {', '.join(row['consequents'])}"
        if len(label) > 35:
            label = label[:35] + "..."
        ax.annotate(label, (row['support'], row['confidence']),
                    fontsize=7, alpha=0.8, ha='left',
                    xytext=(5, 5), textcoords='offset points')

    plt.colorbar(scatter, ax=ax, label='Lift')
    ax.set_xlabel('Support', fontsize=11)
    ax.set_ylabel('Confidence', fontsize=11)
    ax.set_title('Association Rules — Policy Term Relationships\n(size = lift)',
                 fontsize=13, fontweight='bold')

    plt.tight_layout()
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"[FIM] Association rules plot saved to {output_path}")
    return fig


class FrequentItemsetMiner:
    """
    Convenience wrapper for the full FIM pipeline.
    """

    def __init__(self, min_support: float = 0.1, min_confidence: float = 0.5):
        self.min_support = min_support
        self.min_confidence = min_confidence
        self.frequent = None
        self.rules = None
        self.df = None

    def fit(self, chunks: List[Dict]):
        self.df, _ = build_transaction_matrix(chunks)
        self.frequent = run_apriori(self.df, min_support=self.min_support)
        self.rules = get_association_rules_df(
            self.frequent, min_threshold=self.min_confidence
        )

    def suggest(self, query: str, top_n: int = 3) -> List[str]:
        return get_query_suggestions(query, self.rules, top_n=top_n)

    def top_patterns(self, top_n: int = 10) -> List[Dict]:
        if self.frequent is None or len(self.frequent) == 0:
            return []
        top = self.frequent.head(top_n)
        return [
            {"itemset": sorted(list(row["itemsets"])), "support": row["support"]}
            for _, row in top.iterrows()
        ]

    def plot_itemsets(self, output_path: str = None):
        return plot_frequent_itemsets(self.frequent, output_path=output_path)

    def plot_rules(self, output_path: str = None):
        return plot_association_rules(self.rules, output_path=output_path)


if __name__ == "__main__":
    sample_chunks = [
        {"chunk_id": 0, "text": "The minimum GPA requirement is 2.0. Students on probation must improve GPA every semester.", "page_num": 1, "section": "GPA"},
        {"chunk_id": 1, "text": "Attendance policy: students must attend 80% of all course classes or face grade penalty.", "page_num": 2, "section": "Attendance"},
        {"chunk_id": 2, "text": "Students may repeat a course up to two times. GPA recalculated after course repeat.", "page_num": 3, "section": "Repeat"},
        {"chunk_id": 3, "text": "Degree requirements include minimum credit hours, GPA, thesis and advisor approval.", "page_num": 4, "section": "Degree"},
        {"chunk_id": 4, "text": "Academic probation triggered when semester GPA falls below minimum requirement.", "page_num": 5, "section": "Probation"},
        {"chunk_id": 5, "text": "Examination policy: students must pass all core course examinations to earn credit.", "page_num": 6, "section": "Exams"},
    ]

    miner = FrequentItemsetMiner(min_support=0.3, min_confidence=0.5)
    miner.fit(sample_chunks)

    print("\nTop patterns:")
    for p in miner.top_patterns(5):
        print(f"  {p['itemset']} → support={p['support']:.2f}")

    suggestions = miner.suggest("What is the GPA requirement?")
    print("\nQuery suggestions:", suggestions)
