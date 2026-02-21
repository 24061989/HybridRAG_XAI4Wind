# Results

This directory contains pre-computed evaluation results for all four pipelines.
Reviewers can use these to reproduce paper tables without re-running the full pipeline.

## Files

### `hybrid_rag_input_merged.csv`
The merged 1,000-query dataset used as input to the Hybrid-RAG orchestrator.
Columns include: `question`, `gold_answer`, `kg_answer`, `kg_scores`, `vector_answer`, `vector_confidence`, `vector_citations`.

---

### `kg_rag/kg_rag_filtered_1000.csv`
KG-RAG answers and evaluation scores for the 1,000-query evaluation set.

Key columns:
- `question` — input question
- `kg_answer` — Cypher-generated answer (or `[ABSTAIN]` if the KG lacked data)
- `judge_correctness`, `judge_faithfulness`, `judge_relevance`, `judge_context_precision` — LLM judge scores (0–5)

---

### `vector_rag/vector_rag_filtered_1000.csv`
Vector-RAG answers for the 1,000-query set (pre-evaluation).

### `vector_rag/vector_rag_evaluated.csv`
Vector-RAG answers with full evaluation metrics.

### `vector_rag/vector_rag_evaluated.summary.json`
Aggregate statistics for Vector-RAG evaluation.

---

### `discovery_validation/discovery_validation_results.csv`
Per-discovery validation decisions for all 125 candidate discoveries
(queries where Vector-RAG found an answer but KG-RAG abstained).

Key columns:
- `question` — query text
- `vector_answer` — answer provided by Vector-RAG
- `validation_decision` — `SUPPORTED` / `PARTIALLY_SUPPORTED` / `UNSUPPORTED`
- `confidence` — validator confidence score (0–100)
- `recommended_action` — `ACCEPT` / `ACCEPT_WITH_CAVEAT` / `REJECT`

### `discovery_validation/discovery_validation_summary.json`
Summary statistics: 125 candidates → 83 SUPPORTED (66.4%), 28 PARTIALLY_SUPPORTED (22.4%), 14 UNSUPPORTED (11.2%). Overall acceptance rate: **88.8%**.

### `discovery_validation/full_enhanced_results.csv`
Enhanced validation results with extracted source citations and evidence chains for all 111 accepted discoveries.

### `discovery_validation/full_evidence_chains.json`
Structured evidence chains with supporting quotes, source types, and reproducibility instructions.

---

### `hybrid_rag/hybrid_rag_reeval_v2.csv`  ← **Primary result file**
Final hybrid evaluation results with fair-evaluation corrections applied.

Key columns:
- `hybrid_answer` — the selected/synthesized answer
- `hybrid_source` — routing decision (`KG_PRIMARY` / `DISCOVERY` / `VECTOR_FALLBACK` / `COLLABORATIVE`)
- `hybrid_confidence` — answer confidence
- `hybrid_caveat` — any caveats about data provenance
- `judge_correctness`, `judge_faithfulness`, `judge_relevance`, `judge_context_precision` — v2-corrected scores
- `eval_category` — correction category applied (`none` / `cat1_both_abstain` / `cat2_discovery_enriched` / `cat3_answer_vs_abstain`)

### `hybrid_rag/reeval_v2_comparison.json`
Before/after comparison of v2 corrections:
- **Before**: Correctness 4.60, Faithfulness 4.23, Relevance 4.74, Context Precision 3.02
- **After (v2)**: Correctness **4.76**, Faithfulness **4.87**, Relevance **4.94**, Context Precision **4.75**
- **KG-RAG reference**: 4.82 / 4.91 / 4.88 / 4.82

### `hybrid_rag/hybrid_rag_reeval.summary.json`
Summary statistics for the pre-v2 hybrid evaluation.

### `hybrid_rag/reeval_comparison.json`
Detailed comparison across routing categories.
