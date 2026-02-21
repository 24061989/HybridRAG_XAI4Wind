# NL2Cypher Evaluation Pipeline

A comprehensive, production-ready evaluation pipeline for Natural Language to Cypher (NL2Cypher) systems. This pipeline generates Cypher queries from natural language questions, executes them against a Neo4j database, and evaluates the results using multiple metrics including LLM-as-judge, attribution quality, overlap metrics, and semantic similarity.

## Features

- **Dual Cypher Generation Methods**:
  - **LLM-Based**: Uses GPT-4 with Neo4j schema context for flexible generation
  - **Rule-Based**: Fast, deterministic pattern matching (176x faster, no API costs)
- **Strict Guardrails**: Enforces read-only operations, LIMIT clauses, and blocks dangerous operations
- **Comprehensive Comparison**: Multiple Cypher matching strategies (exact, normalized, similarity)
- **Robust Result Parsing**: Canonical normalization of Neo4j results with stable snippet IDs
- **Hard Grounding**: Answer generation with explicit provenance and citation requirements
- **Multi-Metric Evaluation**:
  - LLM-as-judge (correctness, faithfulness, relevance, context precision)
  - Attribution quality (citation correctness, coverage, unsupported claim rate)
  - Overlap metrics (BLEU, ROUGE-1/2/L)
  - Semantic metrics (BERTScore, SentenceTransformer similarity)
- **Checkpointing & Resumability**: Save progress and resume from interruptions
- **Detailed Output**: Row-level CSV, summary report, and error case bundles
- **Generator Comparison Tools**: Compare LLM vs rule-based performance

## Architecture

```
nl2cypher_eval_pipeline/
├── src/                          # Core modules
│   ├── data_loader.py            # CSV loading and validation
│   ├── cypher_generator.py       # Schema-aware Cypher generation
│   ├── cypher_matcher.py         # Cypher comparison and similarity
│   ├── neo4j_executor.py         # Neo4j query execution
│   ├── result_parser.py          # Result normalization and snippet generation
│   ├── answer_generator.py       # Grounded answer generation
│   ├── evaluator.py              # Multi-metric evaluation
│   ├── output_writer.py          # Output generation
│   ├── checkpoint_manager.py     # Checkpoint management
│   └── pipeline.py               # Main orchestration
├── configs/                      # Configuration files
│   └── default.yaml              # Default configuration
├── prompts/                      # LLM prompt templates
│   ├── cypher_generation.txt
│   ├── answer_generation.txt
│   └── judge.txt
├── tests/                        # Unit tests
├── runs/                         # Pipeline run outputs
├── run_pipeline.py               # Main entry point
├── requirements.txt              # Python dependencies
└── README.md                     # This file
```

## Installation

### Prerequisites

- Python 3.8+
- Neo4j database (running and accessible)
- OpenAI API key (get one at https://platform.openai.com/api-keys)

### Setup

1. **Clone or navigate to the repository:**

```bash
cd /home/ubuntu/nl2cypher_eval_pipeline
```

2. **Create and activate virtual environment (recommended):**

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies:**

```bash
pip install -r requirements.txt
```

4. **Download NLTK data (first time only):**

```bash
python -c "import nltk; nltk.download('punkt')"
```

5. **Configure environment variables:**

Create a `.env` file or set environment variables:

```bash
# Required: OpenAI API Key
export OPENAI_API_KEY="your_openai_api_key_here"

# Optional: Neo4j credentials (can also be set in config yaml)
export NEO4J_URI="bolt://localhost:7687"
export NEO4J_USERNAME="neo4j"
export NEO4J_PASSWORD="123456789"
```

Or copy and edit the example file:

```bash
cp .env.example .env
# Edit .env with your OpenAI API key and Neo4j credentials
```

## Configuration

Configuration is managed through YAML files in `configs/`. The default configuration is in `configs/default.yaml`.

### Key Configuration Options

```yaml
# Neo4j Connection
neo4j:
  uri: "bolt://localhost:7687"
  username: "neo4j"
  password: "123456789"
  database: "neo4j"
  timeout: 30

# LLM Model
llm_model: "gpt-4"
temperature: 0.0

# Cypher Generation
cypher_generation:
  method: "llm"  # "llm" or "rulebased" - choose generation method
  default_limit: 50
  enforce_limit: true
  
  # Rule-based specific settings
  rulebased:
    kg_json_path: "/path/to/CompleteKG_XAI4Wind_v1.json"
    similarity_threshold: 0.70

# Output
output_dir: "runs/run_001"
checkpoint_batch_size: 5
```

### Environment Variable Overrides

- `NEO4J_PASSWORD`: Overrides password in config
- `NEO4J_URI`: Overrides Neo4j URI
- `NEO4J_USERNAME`: Overrides username

## Usage

### Basic Usage

Run the pipeline on your CSV file:

```bash
python run_pipeline.py \
  --input /home/ubuntu/Uploads/DistinctQueriesFull.csv \
  --outdir runs/run_001
```

### Advanced Usage

**With custom configuration:**

```bash
python run_pipeline.py \
  --input data.csv \
  --outdir runs/run_002 \
  --config configs/custom.yaml
```

**Resume from checkpoint:**

```bash
python run_pipeline.py \
  --input data.csv \
  --outdir runs/run_001 \
  --resume
```

**Debug mode:**

```bash
python run_pipeline.py \
  --input data.csv \
  --outdir runs/run_001 \
  --log-level DEBUG
```

**Override Neo4j credentials:**

```bash
python run_pipeline.py \
  --input data.csv \
  --outdir runs/run_001 \
  --neo4j-uri bolt://remote-host:7687 \
  --neo4j-password mypassword
```

### Input CSV Format

The input CSV should contain:
- **Question column**: `question`, `query`, `nl_question`, or `user_query`
- **Expected Cypher column** (optional): `code`, `expected_cypher`, `gold_cypher`, or `cypher`

Example:

```csv
question,code
"What are the top 5 wind turbines by capacity?","MATCH (t:Turbine) RETURN t.name, t.capacity ORDER BY t.capacity DESC LIMIT 5"
"Find all maintenance records for turbine T001","MATCH (t:Turbine {id: 'T001'})-[:HAS_MAINTENANCE]->(m:Maintenance) RETURN m"
```

## Rule-Based vs. LLM Generation

The pipeline now supports **two Cypher generation methods**: LLM-based and rule-based. See [RULEBASED_GENERATOR.md](RULEBASED_GENERATOR.md) for detailed documentation.

### Quick Comparison

| Feature | LLM-Based | Rule-Based |
|---------|-----------|------------|
| **Speed** | ~0.1 queries/sec | ~18 queries/sec |
| **Cost** | API calls required | No API costs |
| **Accuracy** | High flexibility | High for known patterns |
| **Offline** | ❌ No | ✅ Yes |
| **Deterministic** | ❌ No | ✅ Yes |
| **Handles novel patterns** | ✅ Yes | ⚠️ Limited |

### Using Rule-Based Generator

Edit `configs/default.yaml`:

```yaml
cypher_generation:
  method: "rulebased"
  rulebased:
    kg_json_path: "/path/to/CompleteKG_XAI4Wind_v1.json"
    similarity_threshold: 0.70
```

Then run normally:

```bash
python run_pipeline.py \
  --input data.csv \
  --outdir runs/rulebased_run
```

### Comparing Generators

Compare both generators on the same dataset:

```bash
python scripts/compare_generators.py \
  --input data.csv \
  --config configs/default.yaml \
  --outdir runs/comparison
```

### Evaluating Rule-Based Standalone

Evaluate rule-based generator without Neo4j:

```bash
python scripts/evaluate_rulebased.py \
  --input data.csv \
  --kg-json /path/to/kg.json \
  --outdir runs/rulebased_eval
```

### When to Use Which Method

**Use Rule-Based** when:
- Speed is critical (<100ms required)
- Cost is a concern (no LLM budget)
- Questions follow known patterns
- Offline/air-gapped environment

**Use LLM** when:
- Handling diverse question types
- Quality over speed
- Novel patterns expected
- Can tolerate 5-10s latency

**Hybrid Approach** (Recommended):
1. Try rule-based first (fast path)
2. Fall back to LLM if confidence low
3. Log patterns for rule improvement

## Output

### Output Directory Structure

```
runs/run_001/
├── results_full.csv           # Row-level results with all metrics
├── summary_report.md          # Aggregated statistics and analysis
├── error_cases/               # Detailed error case bundles
│   ├── <row_id_1>.json
│   ├── <row_id_2>.json
│   └── ...
├── checkpoints/               # Checkpoint files for resumability
│   ├── checkpoint.json
│   └── partial_results.jsonl
└── pipeline_YYYYMMDD_HHMMSS.log  # Pipeline execution log
```

### results_full.csv

Contains one row per input question with columns:
- Basic: `row_id`, `question`, `expected_cypher`, `generated_cypher`
- Cypher matching: `cypher_exact_match`, `cypher_normalized_match`, `cypher_similarity`, `cypher_diff`
- Execution: `expected_exec_status`, `generated_exec_status`, runtimes, record counts
- Parsing: shape signatures, normalized JSON, snippets
- Answers: `gold_answer`, `generated_answer`, full JSON structures
- Judge scores: `judge_correctness`, `judge_faithfulness`, `judge_relevance`, `judge_context_precision`
- Attribution: `num_claims`, `citation_precision`, `citation_coverage`, `unsupported_claim_rate`
- Overlap: BLEU, ROUGE-1/2/L scores
- Semantic: BERTScore, sentence similarity
- Explainability: KG paths count, node counts

### summary_report.md

Markdown report with:
- Success rates for generation and execution
- Cypher matching statistics
- Judge score distributions (mean, median, std, min, max)
- Attribution quality metrics
- Top recurring error tags
- Correlation analysis (Cypher similarity → answer quality)
- Worst 20 cases with diagnostics

### error_cases/

JSON bundles for failed or low-scoring cases, containing:
- Full input (question, expected Cypher)
- Generated Cypher and comparison results
- Execution results (expected and generated)
- Parsed results and snippets
- Generated answers
- Evaluation scores and explanations
- Error traces

## Pipeline Flow

For each row in the input CSV:

1. **Generate Cypher**: Schema-aware generation with guardrails
2. **Compare Cypher**: Exact match, normalized match, similarity score
3. **Execute Expected Cypher**: Run against Neo4j database
4. **Execute Generated Cypher**: Run against Neo4j database
5. **Parse Results**: Normalize both results into canonical JSON + snippets
6. **Generate Gold Answer**: From expected snippets (hard grounded)
7. **Generate Answer**: From generated snippets (hard grounded)
8. **Evaluate**: 
   - LLM judge comparison
   - Attribution quality check
   - Overlap metrics (BLEU, ROUGE)
   - Semantic metrics (BERTScore, SentenceTransformer)
9. **Save Results**: Checkpoint and output

## Evaluation Metrics

### LLM-as-Judge (0-5 scale)

- **Correctness**: Factual accuracy vs. gold answer
- **Faithfulness**: How well claims are grounded in cited evidence
- **Relevance**: Relevance to the question
- **Context Precision**: How well relevant evidence is used

### Attribution Quality

- **Citation Precision**: Proportion of cited claims that are supported
- **Citation Coverage**: Proportion of claims with citations
- **Unsupported Claim Rate**: Proportion of claims without valid support

### Overlap Metrics

- **BLEU**: N-gram overlap with gold answer
- **ROUGE-1/2/L**: Unigram/bigram/longest common subsequence overlap

### Semantic Metrics

- **BERTScore**: Contextual embedding similarity
- **SentenceTransformer Similarity**: Sentence-level cosine similarity

## Error Handling

The pipeline is designed to be robust:

- Per-row error handling (one row failure doesn't stop pipeline)
- Structured error logging with trace IDs
- Checkpointing for resumability
- Graceful degradation (continue with partial results)
- Detailed error bundles for debugging

## Testing

Run unit tests:

```bash
pytest tests/
```

Run with coverage:

```bash
pytest --cov=src tests/
```

Test on a small subset first:

```bash
# Create a test CSV with first 5 rows
head -n 6 /home/ubuntu/Uploads/DistinctQueriesFull.csv > test_small.csv

# Run pipeline
python run_pipeline.py --input test_small.csv --outdir runs/test_run
```

## Troubleshooting

### Neo4j Connection Issues

```bash
# Test connection
python -c "from neo4j import GraphDatabase; driver = GraphDatabase.driver('bolt://localhost:7687', auth=('neo4j', '123456789')); driver.verify_connectivity(); print('Connected!')"
```

### Missing NLTK Data

```bash
python -c "import nltk; nltk.download('punkt')"
```

### OpenAI API Issues

The pipeline requires the `OPENAI_API_KEY` environment variable. Ensure it's set correctly:

```bash
export OPENAI_API_KEY="your_openai_api_key_here"
```

Get your API key from https://platform.openai.com/api-keys

### Out of Memory

For large datasets, reduce `checkpoint_batch_size` in config or process in batches.

## Customization

### Custom Prompts

Edit prompt templates in `prompts/` directory:
- `cypher_generation.txt`: Cypher generation prompt
- `answer_generation.txt`: Answer generation prompt
- `judge.txt`: LLM judge prompt

### Custom Guardrails

Edit `configs/default.yaml`:

```yaml
guardrails:
  blocked_keywords:
    - CREATE
    - DELETE
    # Add more...
  blocked_calls:
    - apoc.
    # Add more...
  allowed_procedures:
    - apoc.meta.schema
    # Whitelist specific procedures
```

### Custom Metrics

Extend `src/evaluator.py` to add your own metrics.

## Performance

- **Single row processing time**: ~10-30 seconds (depends on LLM calls)
- **Checkpointing**: Every 5 rows by default (configurable)
- **Memory usage**: Moderate (~1-2 GB for typical datasets)
- **Parallelization**: Currently sequential (can be extended)

## Citation

If you use this pipeline in your research, please cite:

```bibtex
@software{nl2cypher_eval_pipeline,
  title = {NL2Cypher Evaluation Pipeline},
  year = {2026},
  author = {Abacus.AI},
  version = {1.0.0}
}
```

## License

MIT License

## Support

For issues, questions, or contributions, please contact the development team.

## Acknowledgments

- Built with OpenAI LLM APIs
- Uses Neo4j Python driver
- Evaluation metrics from NLTK, ROUGE, BERTScore, and SentenceTransformers
