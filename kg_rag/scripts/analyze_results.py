#!/usr/bin/env python3
"""Quick analysis script for pipeline results."""
import sys
import pandas as pd
from pathlib import Path

if len(sys.argv) < 2:
    print("Usage: python scripts/analyze_results.py <results_dir>")
    print("Example: python scripts/analyze_results.py runs/test_run")
    sys.exit(1)

results_dir = Path(sys.argv[1])
results_file = results_dir / "results_full.csv"

if not results_file.exists():
    print(f"Error: Results file not found: {results_file}")
    sys.exit(1)

print("=" * 80)
print("Quick Results Analysis")
print("=" * 80)

df = pd.read_csv(results_file)

print(f"\nTotal rows: {len(df)}")

# Execution success
if 'generated_exec_status' in df.columns:
    print("\nExecution Status:")
    print(df['generated_exec_status'].value_counts())

# Cypher matching
if 'cypher_exact_match' in df.columns:
    exact_match_rate = df['cypher_exact_match'].sum() / len(df)
    print(f"\nCypher Exact Match Rate: {exact_match_rate:.1%}")

if 'cypher_normalized_match' in df.columns:
    norm_match_rate = df['cypher_normalized_match'].sum() / len(df)
    print(f"Cypher Normalized Match Rate: {norm_match_rate:.1%}")

if 'cypher_similarity' in df.columns:
    avg_sim = df['cypher_similarity'].mean()
    print(f"Average Cypher Similarity: {avg_sim:.3f}")

# Judge scores
print("\nLLM Judge Scores (0-5 scale):")
judge_cols = ['judge_correctness', 'judge_faithfulness', 'judge_relevance', 'judge_context_precision']
for col in judge_cols:
    if col in df.columns:
        mean_score = df[col].mean()
        print(f"  {col.replace('judge_', '').title()}: {mean_score:.2f}")

# Attribution
print("\nAttribution Quality:")
if 'citation_precision' in df.columns:
    avg_precision = df['citation_precision'].mean()
    print(f"  Average Citation Precision: {avg_precision:.3f}")

if 'citation_coverage' in df.columns:
    avg_coverage = df['citation_coverage'].mean()
    print(f"  Average Citation Coverage: {avg_coverage:.3f}")

if 'unsupported_claim_rate' in df.columns:
    avg_unsupported = df['unsupported_claim_rate'].mean()
    print(f"  Average Unsupported Claim Rate: {avg_unsupported:.3f}")

# Semantic metrics
print("\nSemantic Metrics:")
if 'bertscore_f1' in df.columns:
    avg_bert = df['bertscore_f1'].mean()
    print(f"  Average BERTScore F1: {avg_bert:.3f}")

if 'sentence_similarity' in df.columns:
    avg_sent_sim = df['sentence_similarity'].mean()
    print(f"  Average Sentence Similarity: {avg_sent_sim:.3f}")

print("\n" + "=" * 80)
print(f"For detailed analysis, see: {results_dir / 'summary_report.md'}")
print("=" * 80)
