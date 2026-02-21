# HybridRAG-XAI4Wind

**A Hybrid Retrieval-Augmented Generation Evaluation Pipeline for Wind Turbine Maintenance QA**

This repository contains the full implementation, datasets, and results for the paper:

> *"Combining Structured and Unstructured Knowledge Retrieval for Wind Turbine Maintenance QA: A Hybrid KG-RAG and Vector-RAG Approach"*

The pipeline evaluates three retrieval strategies on a domain-specific wind turbine knowledge base:
- **KG-RAG** — structured retrieval via Neo4j knowledge graph (NL→Cypher)
- **Vector-RAG** — unstructured retrieval via semantic embeddings (ChromaDB)
- **Hybrid-RAG** — intelligent routing combining both, with discovery validation

---

## Table of Contents

1. [Repository Structure](#repository-structure)
2. [Key Results](#key-results)
3. [Setup](#setup)
4. [Running the Pipelines](#running-the-pipelines)
   - [Step 1 — KG-RAG](#step-1--kg-rag-pipeline)
   - [Step 2 — Vector-RAG](#step-2--vector-rag-pipeline)
   - [Step 3 — Discovery Validation](#step-3--discovery-validation)
   - [Step 4 — Hybrid-RAG](#step-4--hybrid-rag-pipeline)
5. [Data](#data)
6. [Results](#results)
7. [Citation](#citation)

---

## Repository Structure

```
HybridRAG-XAI4Wind/
│
├── data/                          # Input datasets and knowledge base
│   ├── CompleteKG_XAI4Wind_v1.json          # Full XAI4Wind knowledge graph export
│   ├── X4I4Schema_NeoConverse_Style_v3.json # KG schema definition
│   ├── labeltolabelschema.json              # Label synonym mappings
│   ├── DistinctQueriesFull.csv              # Full evaluation query set (1,330 queries)
│   ├── DistinctQueriesTest50_cyphertest.csv # Test subset (50 queries)
│   ├── SkillWindManual_FullText.txt         # Wind turbine training manual (source corpus)
│   ├── faulteventdetails_latest.csv         # SCADA fault event descriptions
│   ├── scadadescriptions.csv                # SCADA parameter descriptions
│   └── scadanames.csv                       # SCADA parameter names
│
├── kg_rag/                        # KG-RAG pipeline (NL→Cypher→Neo4j evaluation)
│   ├── src/                       # Core pipeline modules (flat structure)
│   │   ├── pipeline.py            # Main NL2CypherPipeline orchestration
│   │   ├── cypher_generator.py    # LLM-based Cypher generation
│   │   ├── cypher_generator_rulebased.py  # Rule-based Cypher generator (fast)
│   │   ├── cypher_matcher.py      # Cypher similarity comparison
│   │   ├── neo4j_executor.py      # Neo4j query execution
│   │   ├── answer_generator.py    # Hard-grounded answer generation
│   │   ├── evaluator.py           # Multi-metric evaluation (LLM judge, BLEU, ROUGE, BERTScore)
│   │   ├── result_parser.py       # Neo4j result normalization + snippet generation
│   │   ├── data_loader.py         # CSV loading and validation
│   │   ├── llm_client.py          # OpenAI API wrapper with retry logic
│   │   ├── output_writer.py       # CSV + report generation
│   │   ├── checkpoint_manager.py  # Resumable processing checkpoints
│   │   ├── results_regenerator.py # Re-run evaluation from saved results (no Neo4j)
│   │   ├── fast_path_generator.py # Fast-path Cypher generation
│   │   └── json_utils.py          # JSON serialization utilities
│   ├── tests/                     # Unit tests
│   │   ├── test_cypher_matcher.py
│   │   ├── test_data_loader.py
│   │   ├── test_result_parser.py
│   │   └── test_integration.py
│   ├── scripts/                   # Utility scripts
│   │   ├── check_neo4j.py         # Verify Neo4j connectivity
│   │   ├── evaluate_rulebased.py  # Run rule-based evaluation
│   │   ├── analyze_results.py     # Analyze evaluation outputs
│   │   └── compare_generators.py  # Compare LLM vs rule-based generators
│   ├── prompts/                   # LLM prompt templates
│   │   ├── cypher_generation.txt  # Cypher generation system prompt
│   │   ├── answer_generation.txt  # Answer generation prompt
│   │   └── judge.txt              # LLM-as-judge evaluation prompt
│   ├── configs/
│   │   └── default.yaml           # Full pipeline configuration
│   ├── run_pipeline.py            # Main entry point
│   ├── validate_setup.py          # Pre-run setup validation
│   ├── test_rulebased.py          # Quick rule-based generator test
│   ├── requirements.txt
│   └── README.md                  # Detailed KG-RAG usage guide
│
├── vector_rag/                    # Vector-RAG pipeline (embedding + LLM)
│   ├── corpus_builder.py          # Three-tier document chunking
│   ├── indexer.py                 # ChromaDB vector index management
│   ├── answer_generator.py        # LLM answer generation (OpenAI/Anthropic)
│   └── evaluator.py               # Multi-metric evaluation framework
│
├── discovery_validation/          # Validation of Vector-RAG discoveries
│   ├── cross_reference_validator.py   # LLM-as-judge domain validator
│   ├── run_validation.py              # Batch validation runner
│   ├── test_validation.py             # Unit tests
│   └── enhanced_validation/
│       ├── enhanced_validator.py      # Citation extraction + evidence chains
│       ├── run_sample_validation.py   # Validate sample of 10 discoveries
│       └── run_full_validation.py     # Validate all 111 discoveries
│
├── hybrid_rag/                    # Hybrid-RAG orchestration
│   ├── config.py                  # Routing thresholds + provider config
│   ├── orchestrator.py            # Main routing loop (1,000 rows)
│   ├── answer_selector.py         # Per-mode answer selection logic
│   ├── synthesizer.py             # LLM synthesis for COLLABORATIVE mode
│   ├── run_hybrid.py              # Main entry point (routing + evaluation)
│   └── reeval_v2.py               # Fair re-evaluation with scoring corrections
│
├── results/                       # Pre-computed evaluation results
│   ├── kg_rag/
│   │   └── kg_rag_filtered_1000.csv         # KG-RAG results on 1,000-query set
│   ├── vector_rag/
│   │   ├── vector_rag_filtered_1000.csv     # Vector-RAG results on 1,000-query set
│   │   ├── vector_rag_evaluated.csv         # Vector-RAG with evaluation metrics
│   │   └── vector_rag_evaluated.summary.json
│   ├── discovery_validation/
│   │   ├── discovery_validation_results.csv # Per-discovery validation decisions
│   │   ├── discovery_validation_summary.json
│   │   ├── full_enhanced_results.csv        # Enhanced validation with citations
│   │   └── full_evidence_chains.json        # Evidence chain details
│   └── hybrid_rag/
│       ├── hybrid_rag_reeval_v2.csv         # Final hybrid results (fair evaluation)
│       ├── hybrid_rag_reeval.summary.json   # Summary before correction
│       ├── reeval_v2_comparison.json        # Before/after correction comparison
│       └── reeval_comparison.json
│
├── requirements.txt               # Root-level Python dependencies
├── .env.example                   # Environment variable template
├── .gitignore
└── README.md                      # This file
```

---

## Key Results

All evaluation uses an **LLM-as-judge** framework (GPT-4-turbo, 0–5 scale) across four metrics: Correctness, Faithfulness, Relevance, and Context Precision.

### Overall Performance (1,000 queries, LLM judge scores out of 5)

| System | Correctness | Faithfulness | Relevance | Context Precision | Coverage
|--------|:-----------:|:------------:|:---------:|:-----------------:|
| **KG-RAG** | 4.82 | 4.91 | 4.88 | 4.82 | 60.0% |
| **Vector-RAG** | 4.43 | 4.69 | 4.80 | 4.41 | 72.7% |
| **Hybrid-RAG (v1)** | 4.60 | 4.23 | 4.74 | 3.02 | **80.9%** |
| **Hybrid-RAG (v2, fair)** | **4.76** | **4.87** | **4.94** | **4.75** | **80.9%** |

> **Hybrid v2** applies fair-evaluation corrections to account for scoring asymmetries between the systems (see `reeval_v2.py` for full methodology).

### Hybrid Routing Distribution (1,000 queries)

| Mode | Count | Description |
|------|------:|-------------|
| `KG_PRIMARY` | 775 | KG answered — use KG directly |
| `DISCOVERY` | 111 | KG abstained, Vector found validated answer |
| `VECTOR_FALLBACK` | 110 | KG abstained, HIGH-confidence unvalidated Vector answer |
| `COLLABORATIVE` | 4 | Both answered — synthesize |
| `ABSTAIN` | ~0 | Neither answered |

### Discovery Validation (125 candidates)

| Decision | Count | % |
|----------|------:|--:|
| SUPPORTED | 83 | 66.4% |
| PARTIALLY_SUPPORTED | 28 | 22.4% |
| UNSUPPORTED | 14 | 11.2% |
| **Total Accepted** (SUPPORTED + PARTIAL) | **111** | **88.8%** |

---

## Setup

### Prerequisites

- Python 3.9+
- OpenAI API key (required for LLM judge + embeddings)
- Anthropic API key (optional, alternative LLM provider)
- Neo4j 5.x database (required **only** for the KG-RAG pipeline)

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/HybridRAG-XAI4Wind.git
cd HybridRAG-XAI4Wind

# 2. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # Linux/macOS
venv\Scripts\activate           # Windows

# 3. Install root dependencies (Vector-RAG, Discovery, Hybrid)
pip install -r requirements.txt

# 4. Install KG-RAG dependencies (if running the KG pipeline)
pip install -r kg_rag/requirements.txt
```

### Environment Variables

```bash
# Copy the template
cp .env.example .env

# Edit .env and add your API keys
# OPENAI_API_KEY=sk-proj-...
# NEO4J_URI=bolt://localhost:7687   (only needed for KG-RAG)
# NEO4J_PASSWORD=your-password       (only needed for KG-RAG)
```

---

## Running the Pipelines

> **Note**: Pre-computed results are already available in `results/`. You only need to re-run the pipelines if you want to reproduce from scratch or test on new data.

### Step 1 — KG-RAG Pipeline

Converts natural language questions to Cypher queries, executes them against a Neo4j knowledge graph, generates grounded answers, and evaluates them using multi-metric scoring. **Requires a running Neo4j instance** with the XAI4Wind knowledge graph loaded.

```bash
# Install KG-RAG dependencies (including spaCy for the rule-based generator)
pip install -r kg_rag/requirements.txt
python -m spacy download en_core_web_sm

# Validate setup before running
python kg_rag/validate_setup.py

# Run the full pipeline (edit configs/default.yaml first)
python kg_rag/run_pipeline.py --config kg_rag/configs/default.yaml

# Quick smoke test on 5 rows
python kg_rag/run_pipeline.py --config kg_rag/configs/default.yaml --max-rows 5

# Check Neo4j connectivity
python kg_rag/scripts/check_neo4j.py

# Run rule-based generator only (no Neo4j required for schema loading)
python kg_rag/scripts/evaluate_rulebased.py --config kg_rag/configs/default.yaml

# Analyze existing results
python kg_rag/scripts/analyze_results.py --results runs/run_001/results_full.csv

# Compare LLM vs rule-based Cypher generators
python kg_rag/scripts/compare_generators.py --config kg_rag/configs/default.yaml
```

**Two generation modes** (set `cypher_generation.method` in `configs/default.yaml`):
- `rulebased` — fast, deterministic rule-based Cypher generation (used for paper results)
- `llm` — GPT-4-turbo-based generation (more flexible, requires more API calls)

See `kg_rag/README.md` and `kg_rag/QUICKSTART.md` for full documentation.

### Step 2 — Vector-RAG Pipeline

Builds a three-tier vector index from the knowledge graph and training manual, then retrieves and evaluates answers using an LLM.

```python
from vector_rag import CorpusBuilderV2, VectorIndex, AnswerGenerator, VectorRAGEvaluator
from dotenv import load_dotenv
import pandas as pd

load_dotenv()

# 1. Build corpus (three-tier chunking: KG entities, manual sections, cross-refs)
builder = CorpusBuilderV2(
    kg_path="data/CompleteKG_XAI4Wind_v1.json",
    manual_path="data/SkillWindManual_FullText.txt",
    scada_descriptions_path="data/scadadescriptions.csv",
    scada_names_path="data/scadanames.csv",
    fault_events_path="data/faulteventdetails_latest.csv"
)
chunks = builder.build()  # ~1,600 chunks

# 2. Index chunks into ChromaDB
index = VectorIndex(collection_name="xai4wind")
index.index_chunks(chunks)

# 3. Answer questions
questions_df = pd.read_csv("data/DistinctQueriesFull.csv")
generator = AnswerGenerator()   # defaults to OpenAI

results = []
for _, row in questions_df.iterrows():
    retrieved = index.retrieve_chunks(row["question"], k=5)
    result = generator.generate_answer_v2(row["question"], retrieved)
    results.append(result)

# 4. Evaluate
evaluator = VectorRAGEvaluator()
evaluated_df = evaluator.evaluate_batch(results_df, gold_df)
evaluated_df.to_csv("results/vector_rag/vector_rag_evaluated.csv", index=False)
```

### Step 3 — Discovery Validation

Validates Vector-RAG answers found for queries where KG-RAG abstained.

```bash
# Run validation on the discovery candidates
python discovery_validation/run_validation.py

# Enhanced validation with citation extraction (runs on full 111 discoveries)
python discovery_validation/enhanced_validation/run_full_validation.py

# Quick smoke test on 10 samples
python discovery_validation/enhanced_validation/run_sample_validation.py
```

Input: `results/kg_rag/kg_rag_filtered_1000.csv` + `results/vector_rag/vector_rag_filtered_1000.csv`

Output: `results/discovery_validation/discovery_validation_results.csv`

### Step 4 — Hybrid-RAG Pipeline

Routes each query to the best answer source (KG-PRIMARY, DISCOVERY, VECTOR_FALLBACK, or COLLABORATIVE).

```bash
# From project root — full pipeline (routing + evaluation)
python hybrid_rag/run_hybrid.py

# Options
python hybrid_rag/run_hybrid.py --max-rows 20          # smoke test
python hybrid_rag/run_hybrid.py --skip-eval            # routing only (fast)
python hybrid_rag/run_hybrid.py --provider anthropic   # use Claude instead
python hybrid_rag/run_hybrid.py --no-resume            # fresh start

# Apply fair-evaluation corrections (v2)
python hybrid_rag/reeval_v2.py

# Dry-run preview
python hybrid_rag/reeval_v2.py --dry-run
```

**Expected runtimes:**
- Routing only: < 1 minute (no LLM calls)
- + LLM judge (1,000 rows): 45–90 minutes
- + Semantic metrics (BERTScore): add 2–3 hours

---

## Data

### Knowledge Base

| File | Description |
|------|-------------|
| `CompleteKG_XAI4Wind_v1.json` | Complete XAI4Wind knowledge graph (nodes + relationships) |
| `X4I4Schema_NeoConverse_Style_v3.json` | KG schema in NeoConverse format |
| `labeltolabelschema.json` | Label synonym/alias mappings |
| `SkillWindManual_FullText.txt` | Wind turbine O&M training manual (source for Vector-RAG) |
| `faulteventdetails_latest.csv` | SCADA fault event details |
| `scadadescriptions.csv` | SCADA parameter descriptions |
| `scadanames.csv` | SCADA parameter names |

### Query Sets

| File | Queries | Description |
|------|--------:|-------------|
| `DistinctQueriesFull.csv` | 1,330 | Full evaluation set with gold answers |
| `DistinctQueriesTest50_cyphertest.csv` | 50 | Test subset for quick Cypher validation |

The 1,000-query filtered set used in the paper is produced during the Vector-RAG evaluation step (removing duplicate/near-duplicate questions).

---

## Results

Pre-computed results are stored in `results/` and can be used to reproduce paper tables without re-running the full pipeline.

| File | Description |
|------|-------------|
| `results/kg_rag/kg_rag_filtered_1000.csv` | KG-RAG answers + scores (1,000 queries) |
| `results/vector_rag/vector_rag_evaluated.csv` | Vector-RAG answers + all evaluation metrics |
| `results/vector_rag/vector_rag_evaluated.summary.json` | Vector-RAG aggregate statistics |
| `results/discovery_validation/discovery_validation_results.csv` | Per-discovery validation decisions |
| `results/discovery_validation/discovery_validation_summary.json` | Discovery validation statistics |
| `results/discovery_validation/full_enhanced_results.csv` | Enhanced validation with source citations |
| `results/discovery_validation/full_evidence_chains.json` | Full evidence chain details |
| `results/hybrid_rag/hybrid_rag_reeval_v2.csv` | **Final hybrid results** (fair evaluation) |
| `results/hybrid_rag/reeval_v2_comparison.json` | Before/after v2 correction comparison |
| `results/hybrid_rag/hybrid_rag_reeval.summary.json` | Hybrid summary statistics (pre-correction) |

---

## Citation

If you use this code or data in your research, please cite:

```bibtex
@misc{hybridrag-xai4wind-2025,
  title   = {HybridRAG-XAI4Wind: A Hybrid KG-RAG and Vector-RAG Evaluation Pipeline
             for Wind Turbine Maintenance QA},
  author  = {[Author Name(s)]},
  year    = {2025},
  url     = {https://github.com/<your-username>/HybridRAG-XAI4Wind}
}
```

---

## License

This project is released for research reproducibility purposes. The XAI4Wind knowledge graph and training manual data are proprietary to the respective dataset providers. Code is available under the MIT License.
