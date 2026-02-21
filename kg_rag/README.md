# NL2Cypher Pipeline

A production-ready, schema-driven Natural Language to Cypher conversion pipeline with integrated repair loop capabilities.

## Overview

This pipeline converts natural language questions into Cypher queries for Neo4j, using:

- **LLM-based dynamic planning** - No hardcoded classification rules; all query planning is done by GPT-4
- **Schema-driven generation** - All Cypher queries use only labels, relationships, and properties from the schema
- **Intelligent repair loop** - Automatically fixes failed queries using multiple strategies
- **Pluggable schema adapters** - Support for different schema formats (NeoConverse-style, full graph exports)

### Key Features

1. **Dynamic Query Planning**: LLM analyzes questions against schema context to determine query type, relevant labels, and entity strings
2. **Schema Validation**: All generated Cypher is validated against the schema before execution
3. **Repair Strategies**:
   - Repeated Pattern Detection (anti-loop protection)
   - Unlabeled-Target Fallback (removes label constraints when needed)
   - Concept-Family Coverage Lock (ensures results match expected types)
4. **Configuration-driven**: All behavior controlled via YAML configuration

## Installation

### Requirements

- Python 3.9+
- Neo4j database (for execution)
- OpenAI API key

### Setup

```bash
# Clone or copy the repository
cd nl2cypher_pipeline

# Install dependencies
pip install -e .

# Or with requirements
pip install openai neo4j pyyaml pydantic python-dotenv pytest
```

### Environment Variables

Create a `.env` file or export these variables:

```bash
export OPENAI_API_KEY="sk-..."
export NEO4J_URI="bolt://localhost:7687"
export NEO4J_USER="neo4j"
export NEO4J_PASSWORD="your-password"
```

## Configuration

Configuration is done via YAML files. See `configs/` for examples.

### Configuration Schema

```yaml
llm:
  api_key: ${OPENAI_API_KEY}     # Can use env vars with ${VAR} syntax
  model: gpt-4o                   # LLM model to use
  temperature: 0.0                # Lower = more deterministic
  max_tokens: 4096                # Max response tokens

neo4j:
  uri: ${NEO4J_URI:-bolt://localhost:7687}  # Supports default values
  user: ${NEO4J_USER:-neo4j}
  password: ${NEO4J_PASSWORD}

schema:
  source: schema_file             # "schema_file" or "neo4j_export"
  path: /path/to/schema.json      # Path to schema/export file

pipeline:
  max_retries: 3                  # Max LLM retries
  query_limit: 100                # Default LIMIT for queries
  timeout: 30                     # Neo4j query timeout (seconds)

repair:
  enable_repeated_pattern_detection: true   # Anti-loop protection
  enable_unlabeled_target_fallback: true    # Remove labels on failure
  enable_concept_family_lock: true          # Validate result types
  max_repair_attempts: 5                    # Max repair iterations
```

### Schema Sources

#### 1. Schema File (`schema_file`)

NeoConverse-style JSON format:

```json
[{
  "schema": [
    {
      "relationship": "AFFECTS",
      "source": {"label": ["Alarm"], "properties": ["alarm_no", "description"]},
      "target": {"label": ["Component"], "properties": ["name"]}
    }
  ]
}]
```

#### 2. Graph Export (`neo4j_export`)

Full graph export format:

```json
[
  {"type": "node", "id": "1", "labels": ["Alarm"], "properties": {"alarm_no": 101}},
  {"type": "relationship", "label": "AFFECTS", "start": {"id": "1", "labels": ["Alarm"]}, "end": {"id": "2", "labels": ["Component"]}}
]
```

## Usage

### CLI Interface

```bash
# Run a query
python -m src.cli run --config configs/wind_turbine_export.yaml \
    --question "What alarms affect the Yaw System?"

# Validate configuration
python -m src.cli validate --config configs/wind_turbine_export.yaml

# Test Neo4j connection
python -m src.cli test-connection --config configs/wind_turbine_export.yaml

# Verbose output
python -m src.cli run -v --config configs/wind_turbine_export.yaml \
    --question "What alarms affect the Yaw System?"

# Save output to file
python -m src.cli run --config configs/wind_turbine_export.yaml \
    --question "What alarms affect the Yaw System?" \
    --output result.json
```

### Batch Processing

Process multiple questions from a CSV file in one command:

```bash
# Basic batch processing
python -m src.cli batch \
    --config configs/wind_turbine_export.yaml \
    --input questions.csv \
    --output results.csv

# Process only first 5 questions (for testing)
python -m src.cli batch \
    --config configs/wind_turbine_export.yaml \
    --input questions.csv \
    --output results.csv \
    --limit 5

# With verbose output
python -m src.cli batch -v \
    --config configs/wind_turbine_export.yaml \
    --input questions.csv \
    --output results.csv

# Custom question column name
python -m src.cli batch \
    --config configs/wind_turbine_export.yaml \
    --input queries.csv \
    --output results.csv \
    --question-column "nl_query"
```

#### Input CSV Format

The input CSV must have a column containing the questions (default: `question`):

```csv
question,category,priority
What alarms affect the Yaw System?,alarms,high
Show all preventive actions for Pitch System,actions,medium
What fault events affect the Transformer?,faults,high
```

#### Output CSV Format

The output CSV preserves all original columns and adds:

| Column | Description |
|--------|-------------|
| `final_cypher` | The final generated Cypher query |
| `record_count` | Number of records returned |
| `success` | Boolean (True/False) |
| `attempts` | Number of attempts made |
| `failure_reasons` | Semicolon-separated list of failure reasons |
| `execution_time_ms` | Processing time in milliseconds |
| `matched_labels` | Labels matched from schema |
| `matched_relationships` | Relationships matched |
| `query_type` | Type of query (lookup, neighborhood, etc.) |
| `concept_families` | Concept families identified |
| `error_message` | Error message if processing failed |

#### Batch Processing Summary

After processing, a summary is displayed:

```
============================================================
BATCH PROCESSING SUMMARY
============================================================
Total questions processed: 50
Successful queries:        42 (84.0%)
Failed queries:            8 (16.0%)
Average execution time:    1523.45 ms
Total execution time:      76.17 s

Failure breakdown:
  - empty_result: 5
  - syntax_error: 2
  - timeout: 1
============================================================
```

### Output Format

```json
{
  "question": "What alarms affect the Yaw System?",
  "success": true,
  "final_cypher": "MATCH (n)-[:AFFECTS]-(p {name: \"Yaw System\"}) RETURN n LIMIT 100",
  "records": [...],
  "record_count": 14,
  "attempts": [
    {
      "attempt": 1,
      "cypher": "MATCH (n:Alarm)-[:AFFECTS]-(p:Component {name: \"Yaw System\"}) RETURN n",
      "status": "empty_result",
      "reason": "Query returned no results",
      "strategy": "initial"
    },
    {
      "attempt": 2,
      "cypher": "MATCH (n)-[:AFFECTS]-(p {name: \"Yaw System\"}) RETURN n LIMIT 100",
      "status": "success",
      "record_count": 14,
      "strategy": "unlabeled_target"
    }
  ],
  "failure_breakdown": {"empty_result": 1},
  "query_plan": {
    "query_type": "neighborhood",
    "concept_families": ["alarms"],
    "entity_strings": ["Yaw System"],
    "candidate_labels": ["Alarm", "Alarm01", "Alarm02"],
    "candidate_relationships": ["AFFECTS"]
  }
}
```

### Programmatic Usage

```python
from src.config import load_config
from src.cli import run_pipeline

config = load_config("configs/wind_turbine_export.yaml")
result = run_pipeline(config, "What alarms affect the Yaw System?")

print(f"Success: {result['success']}")
print(f"Records: {result['record_count']}")
print(f"Final Cypher: {result['final_cypher']}")
```

## Architecture

```
src/
├── cli.py              # Command-line interface
├── batch_processor.py  # Batch processing for CSV files
├── config.py           # Configuration loading and validation
├── llm/
│   ├── client.py       # OpenAI API wrapper
│   └── prompts.py      # LLM prompt templates
├── schema/
│   ├── adapter_base.py         # Abstract schema interface
│   ├── adapter_from_schema_file.py  # NeoConverse format parser
│   └── adapter_from_export.py       # Graph export parser
├── planning/
│   └── planner.py      # LLM-based query planning
├── cypher/
│   ├── generator.py    # Cypher query generation
│   └── validator.py    # Schema validation & guardrails
├── execution/
│   └── neo4j_runner.py # Neo4j query execution
└── repair/
    ├── repair_loop.py      # Main repair orchestration
    ├── pattern_detector.py # Repeated pattern detection
    └── result_evaluator.py # Result validation
```

## Repair Loop

The repair loop implements three critical features:

### 1. Repeated Pattern Detection

Prevents infinite loops by detecting when similar queries are generated repeatedly:

```python
# Queries are normalized (whitespace, LIMIT values, variable names)
# and hashed to detect duplicates
"MATCH (n:Label) RETURN n LIMIT 10"  # Hash: abc123
"MATCH (x:Label) RETURN x LIMIT 50"  # Also Hash: abc123 (same pattern!)
```

### 2. Unlabeled-Target Fallback

When labeled queries fail (wrong label assumption), removes label constraints:

```cypher
-- Initial (fails)
MATCH (n:Alarm)-[:AFFECTS]-(p:Component {name: "Yaw System"}) RETURN n

-- Unlabeled fallback (succeeds)
MATCH (n)-[:AFFECTS]-(p {name: "Yaw System"}) RETURN n
```

### 3. Concept-Family Coverage Lock

Validates that results contain expected node types:

```python
# Question: "What alarms affect the Yaw System?"
# Expected: Results should contain nodes with labels starting with "Alarm"
# If results only contain "Component" nodes -> repair triggered
```

## Schema Adapter Guide

### Creating a Custom Adapter

```python
from src.schema.adapter_base import SchemaAdapter

class MyCustomAdapter(SchemaAdapter):
    def __init__(self, file_path: str):
        # Parse your custom schema format
        pass
    
    def get_node_labels(self) -> List[str]:
        # Return all node labels
        return [...]
    
    def get_relationship_types(self) -> List[str]:
        # Return all relationship types
        return [...]
    
    def get_properties(self, label: str) -> List[str]:
        # Return properties for a label
        return [...]
    
    def get_adjacency(self) -> Dict[str, List[Tuple[str, str]]]:
        # Return label-to-label connections
        # {source_label: [(rel_type, target_label), ...]}
        return {...}
```

### Registering Custom Adapters

Edit `src/schema/__init__.py`:

```python
def create_adapter(source: str, path: str) -> SchemaAdapter:
    if source == "my_custom":
        return MyCustomAdapter(path)
    # ... existing adapters
```

## Testing

```bash
# Run all tests
pytest tests/ -v

# Run specific test file
pytest tests/test_repeated_pattern.py -v

# Run with coverage
pytest tests/ --cov=src --cov-report=html
```

### Test Coverage

- `test_repeated_pattern.py` - Normalized hashing and duplicate detection
- `test_unlabeled_target_fallback.py` - Fallback pattern generation
- `test_concept_family_lock.py` - Result type validation

## Troubleshooting

### Common Issues

**"LLM API key is not set"**
- Ensure `OPENAI_API_KEY` environment variable is set
- Or set it directly in the config YAML

**"Schema file not found"**
- Check the `schema.path` in your config
- Ensure the path is absolute or relative to working directory

**"Connection refused" to Neo4j**
- Verify Neo4j is running
- Check `NEO4J_URI` (default: bolt://localhost:7687)
- Verify credentials

**Empty results for all queries**
- Check if the entity strings exist in your database
- Try with `enable_unlabeled_target_fallback: true`
- Verify schema matches actual database structure

### Debug Mode

```bash
# Enable verbose logging
python -m src.cli run -v --config configs/config.yaml --question "..."
```

## Examples

### Wind Turbine Domain

```bash
# Using full graph export
python -m src.cli run --config configs/wind_turbine_export.yaml \
    --question "What alarms affect the Yaw System?"

# Using schema file
python -m src.cli run --config configs/wind_turbine_schema.yaml \
    --question "What fault events affect the Transformer?"

# More examples
python -m src.cli run --config configs/wind_turbine_export.yaml \
    --question "Show all preventive actions for the Pitch System"

python -m src.cli run --config configs/wind_turbine_export.yaml \
    --question "What features are monitored by SCADA?"
```

## License

MIT License

## Contributing

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Submit a pull request

## Changelog

### v1.1.0
- Added batch processing capability for CSV files
- New `batch` CLI command to process multiple questions
- Detailed output metrics (success rate, execution time, failure breakdown)
- Progress tracking and summary reporting

### v1.0.0
- Initial production-ready release
- LLM-based dynamic planning (no hardcoded classification)
- Schema-driven Cypher generation
- Repair loop with 3 critical features
- Support for NeoConverse and export schema formats
- CLI interface with validation and connection testing
