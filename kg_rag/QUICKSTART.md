# Quick Start Guide

## Prerequisites Check

✅ **All Python components validated successfully!**

Run validation anytime with:
```bash
python validate_setup.py
```

## What's Needed Before Running

### 1. Neo4j Database

The pipeline requires a running Neo4j database. The provided credentials are:
- **URI**: `bolt://localhost:7687`
- **Username**: `neo4j`
- **Password**: `123456789`
- **Database**: `neo4j`

**Test Neo4j connection:**
```bash
python3 -c "from neo4j import GraphDatabase; driver = GraphDatabase.driver('bolt://localhost:7687', auth=('neo4j', '123456789')); driver.verify_connectivity(); print('Connected!')"
```

If Neo4j is not running, you have several options:

#### Option A: Start existing Neo4j service
```bash
sudo systemctl start neo4j  # Linux
# or
neo4j start  # If installed locally
```

#### Option B: Run Neo4j in Docker
```bash
docker run -d \
  --name neo4j \
  -p 7687:7687 -p 7474:7474 \
  -e NEO4J_AUTH=neo4j/123456789 \
  neo4j:latest
```

#### Option C: Load provided data export
If you have the CompleteKG_XAI4Wind_v1.json export:
1. Start Neo4j
2. Import data using: `cypher-shell` or Neo4j Browser
3. Or use APOC procedures for JSON import

### 2. OpenAI API

Set your OpenAI API key:

```bash
export OPENAI_API_KEY="your_openai_api_key_here"
```

Get your API key from https://platform.openai.com/api-keys

## Running the Pipeline

### Test Run (5 questions)

```bash
cd /home/ubuntu/nl2cypher_eval_pipeline

python run_pipeline.py \
  --input test_small.csv \
  --outdir runs/test_run \
  --log-level INFO
```

**Expected output:**
- `runs/test_run/results_full.csv` - Row-level metrics
- `runs/test_run/summary_report.md` - Aggregated analysis
- `runs/test_run/error_cases/` - Detailed error bundles
- `runs/test_run/pipeline_*.log` - Execution log

### Full Run (All questions)

```bash
python run_pipeline.py \
  --input /home/ubuntu/Uploads/DistinctQueriesFull.csv \
  --outdir runs/full_run
```

### Resume from Checkpoint

If interrupted, resume with:
```bash
python run_pipeline.py \
  --input /home/ubuntu/Uploads/DistinctQueriesFull.csv \
  --outdir runs/full_run \
  --resume
```

## Understanding the Output

### 1. results_full.csv

Main results file with one row per question:

**Key columns:**
- `row_id`, `question`, `expected_cypher`, `generated_cypher`
- `cypher_exact_match`, `cypher_normalized_match`, `cypher_similarity`
- `judge_correctness`, `judge_faithfulness`, `judge_relevance`, `judge_context_precision` (0-5 scale)
- `citation_precision`, `citation_coverage`, `unsupported_claim_rate`
- `bleu`, `rouge1_f1`, `rouge2_f1`, `rougeL_f1`
- `bertscore_f1`, `sentence_similarity`

### 2. summary_report.md

Statistical summary with:
- Success rates (generation, execution, empty results, errors)
- Cypher matching statistics
- Judge score distributions
- Attribution quality metrics
- Top error tags
- Correlation analysis
- Worst 20 cases

### 3. error_cases/

JSON files for each failed/low-scoring case with full context for debugging.

## Performance Expectations

**Per-row processing time:** ~10-30 seconds
- Cypher generation: ~3-5s
- Neo4j execution: ~1-5s  
- Answer generation: ~5-10s
- Evaluation: ~5-10s

**For 100 questions:** ~30-60 minutes
**For 1000 questions:** ~5-10 hours

**Checkpointing:** Every 5 rows (configurable in `configs/default.yaml`)

## Configuration

Edit `configs/default.yaml` to customize:

```yaml
# Cypher generation
cypher_generation:
  default_limit: 50        # Change LIMIT value
  enforce_limit: true      # Force LIMIT on all queries

# Checkpointing
checkpoint_batch_size: 5   # Save every N rows

# Neo4j
neo4j:
  timeout: 30              # Query timeout in seconds
```

## Common Issues

### Issue: "Neo4j connection refused"
**Solution:** Start Neo4j database (see Neo4j Database section above)

### Issue: "OPENAI_API_KEY not found"
**Solution:** Set your OpenAI API key:
```bash
export OPENAI_API_KEY="your_openai_api_key_here"
```
Get your API key from https://platform.openai.com/api-keys

### Issue: "Out of memory"
**Solution:** 
- Process in smaller batches
- Reduce `checkpoint_batch_size` in config
- Or use a machine with more RAM

### Issue: Pipeline interrupted
**Solution:** Use `--resume` flag to continue from last checkpoint

## Customization Examples

### Custom prompt for Cypher generation

Edit `prompts/cypher_generation.txt` and update config:
```yaml
prompts:
  cypher_generation: "prompts/my_custom_cypher_prompt.txt"
```

### Change LLM model

Edit `configs/default.yaml`:
```yaml
llm_model: "gpt-4-turbo"  # or any other supported model
```

### Add custom guardrails

Edit `configs/default.yaml`:
```yaml
guardrails:
  blocked_keywords:
    - CREATE
    - DELETE
    - MY_CUSTOM_KEYWORD
```

## Next Steps

1. ✅ **Start Neo4j** (if not already running)
2. ✅ **Run test pipeline** on 5 questions
3. ✅ **Inspect outputs** in `runs/test_run/`
4. ✅ **Run full pipeline** on all questions
5. ✅ **Analyze results** using summary_report.md and results_full.csv

## Support

For detailed documentation, see `README.md`

For code details, see inline documentation in `src/` modules

For issues or questions, check the logs in `runs/*/pipeline_*.log`
