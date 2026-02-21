# Rule-Based Cypher Generator

This document explains the rule-based approach for generating Cypher queries from natural language questions, implemented as an alternative to the LLM-based generator.

## Overview

The rule-based Cypher generator uses **pattern matching**, **entity extraction**, and **schema-aware query construction** without relying on LLMs. It's designed to be:

- **Fast**: ~18 queries/second (vs. ~0.1 queries/second for LLM)
- **Deterministic**: Same input always produces same output
- **Offline**: No API calls required once initialized
- **Cost-effective**: No LLM API costs
- **Transparent**: Easy to understand and debug the logic

## Architecture

### Core Components

1. **SchemaIndex**: Parses KG JSON and builds queryable indices
   - Node labels, relationship types, properties
   - Node names (instances)
   - Connectivity graph for path finding
   - Category detection (nodes with many TYPE/ACTION relationships)

2. **SemanticMatcher**: Matches NL text to schema elements
   - **Exact matching**: Direct string matches (case-insensitive)
   - **Substring matching**: Partial matches within text
   - **Semantic matching**: Uses SentenceTransformers for similarity

3. **IntentClassifier**: Classifies question intent
   - LOOKUP: Basic node/property retrieval
   - NEIGHBORHOOD: Finding connected nodes
   - AGGREGATION: Count/list queries
   - PATH: Finding paths between nodes
   - PROPERTY: Specific property access
   - FILTERING: Conditional queries

4. **AdvancedQueryBuilder**: Constructs Cypher queries
   - **Bidirectional matching**: Uses `-[:REL]-` instead of `-[:REL]->`
   - **Multi-hop patterns**: Handles category→instance→target chains
   - **Property detection**: Recognizes specific property patterns

### Pipeline Flow

```
Natural Language Question
         ↓
[1] Schema Matching
    - Extract entities (labels, names, relationships, properties)
    - Use exact, substring, and semantic matching
         ↓
[2] Intent Classification
    - Analyze question patterns
    - Detect aggregation indicators
    - Score different intents
         ↓
[3] Query Construction
    - Select appropriate query template
    - Build MATCH, WHERE, RETURN clauses
    - Apply guardrails (read-only, LIMIT)
         ↓
Generated Cypher Query
```

## Key Features

### 1. Bidirectional Relationship Matching

The generator uses **bidirectional relationship patterns** to handle varying relationship directions in the graph:

```cypher
# Instead of:
MATCH (n)-[:AFFECTS]->(p{name:"Transformer"})

# We use:
MATCH (n)-[:AFFECTS]-(p{name:"Transformer"})
```

This matches relationships regardless of their stored direction, making queries more robust.

### 2. Multi-Hop Pattern Detection

The generator recognizes **multi-hop traversal patterns** commonly seen in wind turbine data:

**Pattern 1: Category→Instance→Target (TYPE relationships)**
```
Question: "What fault events affect the Transformer?"
Query: MATCH(n:FaultEvents)-[:TYPE]-(p)-[:AFFECTS]-(q{name:"Transformer"}) RETURN p
```

**Pattern 2: Category→Action→Target (ACTION relationships)**
```
Question: "Show preventive actions for Transformer"
Query: MATCH(n:Preventive)-[:ACTION]-(p)-[:FOR]-(q{name:"Transformer"}) RETURN p
```

### 3. Property Pattern Recognition

The generator detects specific property access patterns:

```python
# Patterns mapped to properties:
"general corrective activities" → n.CorrectiveActivities
"general inspection activities" → n.InspectionActivities
"maintenance images" → n.image_url
"visual inspection images" → n.visualinspection_image_url
```

### 4. Guardrails

Same guardrails as LLM generator:
- ✅ Read-only operations (MATCH, WHERE, RETURN)
- ❌ Blocks write operations (CREATE, MERGE, DELETE, SET)
- ❌ Blocks dangerous CALL procedures
- ✅ Optional LIMIT enforcement

## Performance Analysis

### Evaluation Results (Full Dataset: 1,613 queries)

**Overall Metrics:**
- ✅ **Exact Match Rate**: 8.93% (144/1613)
- 📈 **Average Similarity**: 59.27%
- ⚡ **Speed**: 17.65 queries/second
- ⏱️ **Avg Generation Time**: 55.9ms

**Performance by Question Category:**

| Category | Count | Exact Match | Avg Similarity | Status |
|----------|-------|-------------|----------------|--------|
| details | 13 | **100.0%** | 100.0% | ✅ Excellent |
| general_image | 13 | **100.0%** | 100.0% | ✅ Excellent |
| visual_image | 13 | **100.0%** | 100.0% | ✅ Excellent |
| predictive_actions_multihop | 13 | **100.0%** | 100.0% | ✅ Excellent |
| general_property | 41 | **95.1%** | 98.9% | ✅ Excellent |
| preventive_actions_multihop | 26 | 50.0% | 94.7% | ⚠️ Good |
| alarms_affecting | 71 | 18.3% | 64.6% | ⚠️ Fair |
| fault_events_multihop | 92 | 14.1% | 60.2% | ⚠️ Fair |
| parts_of | 26 | 0.0% | 71.8% | ❌ Poor |
| different_fault_events | 24 | 0.0% | 94.2% | ❌ Poor |
| other | 1281 | 1.1% | 54.4% | ❌ Poor |

### Key Insights

1. **Strength: Predefined Patterns**
   - 100% accuracy on patterns it was designed for
   - Very reliable for common query types
   - Fast and deterministic

2. **Weakness: Novel Patterns**
   - Poor performance on "other" category (79% of dataset)
   - Struggles with variations of known patterns
   - Cannot adapt to new patterns without code changes

3. **Speed Advantage**
   - **176x faster** than LLM approach (17.65 vs ~0.1 queries/sec)
   - No network latency
   - No API rate limits

## When to Use Rule-Based vs. LLM

### Use Rule-Based When:

✅ **Speed is critical**
   - Real-time applications
   - High-volume batch processing
   - Interactive UIs requiring <100ms response

✅ **Cost is a concern**
   - Large-scale deployments
   - No LLM API budget
   - Offline/air-gapped environments

✅ **Questions follow known patterns**
   - Repetitive query types
   - Well-defined domain vocabulary
   - Limited question variations

✅ **Transparency is required**
   - Need to debug/explain query generation
   - Regulatory compliance requirements
   - Easy to maintain and modify

### Use LLM When:

✅ **Flexibility is needed**
   - Novel question types
   - Natural language variations
   - Complex reasoning required

✅ **Accuracy over speed**
   - Quality more important than latency
   - Can tolerate 5-10s response time
   - Budget for API calls

✅ **Evolving requirements**
   - Frequently changing query patterns
   - New domains or schemas
   - No time for rule engineering

### Hybrid Approach (Recommended)

For production systems, consider a **hybrid approach**:

1. **Fast Path (Rule-Based)**:
   - Try rule-based generator first
   - If confidence is high → return immediately
   - If confidence is low → fall back to LLM

2. **Fallback (LLM)**:
   - Handle edge cases and novel patterns
   - Provide broader coverage
   - Log failures to improve rules

3. **Continuous Improvement**:
   - Monitor LLM fallback patterns
   - Add new rules for common patterns
   - Gradually shift more queries to fast path

## Configuration

### Switching Between Methods

Edit `configs/default.yaml`:

```yaml
cypher_generation:
  method: "rulebased"  # or "llm"
  
  rulebased:
    kg_json_path: "/path/to/CompleteKG_XAI4Wind_v1.json"
    similarity_threshold: 0.70
```

### Running Evaluation

Evaluate rule-based generator standalone:

```bash
python scripts/evaluate_rulebased.py \
  --input /path/to/DistinctQueriesFull.csv \
  --kg-json /path/to/CompleteKG_XAI4Wind_v1.json \
  --outdir runs/rulebased_eval
```

Compare both generators (requires Neo4j):

```bash
python scripts/compare_generators.py \
  --input /path/to/questions.csv \
  --config configs/default.yaml \
  --outdir runs/comparison
```

### Run full pipeline with rule-based:

```bash
python run_pipeline.py \
  --input /path/to/questions.csv \
  --outdir runs/rulebased_run \
  --config configs/default.yaml
```

## Extending the Rule-Based Generator

### Adding New Patterns

To add support for new question patterns:

1. **Identify the pattern** in failed queries
2. **Add intent detection** in `IntentClassifier`:
   ```python
   if re.search(r'your_pattern', question_lower):
       intent_scores['YOUR_INTENT'] += 2.0
   ```

3. **Add query builder** in `QueryBuilder` or `AdvancedQueryBuilder`:
   ```python
   def _build_your_intent_query(self, context: QueryContext) -> str:
       # Your query construction logic
       return cypher_query
   ```

4. **Update build_query** to handle new intent:
   ```python
   elif context.intent == 'YOUR_INTENT':
       return self._build_your_intent_query(context)
   ```

5. **Test** with example questions
6. **Rerun evaluation** to measure improvement

### Adding Property Patterns

To add new property patterns:

```python
# In _build_property_query method:
property_patterns = {
    'your pattern': 'YourPropertyName',
    # ... existing patterns
}
```

### Adding Category Detection

To add new multi-hop categories:

```python
# In _detect_category method:
if 'your_category_pattern' in question_lower:
    if 'YourCategory' in self.schema.node_names:
        node = self.schema.get_node_by_name('YourCategory')
        if node:
            return (node.primary_label, 'YourCategory', 'REL_TYPE', 'TARGET_REL')
```

## Troubleshooting

### Low Match Rate

**Symptom**: Overall exact match rate < 20%

**Solutions**:
1. Check if dataset contains many novel patterns
2. Review failures in `evaluation_report.md`
3. Identify common failure patterns
4. Add rules for top failure categories
5. Consider hybrid approach for remaining cases

### Incorrect Property Detection

**Symptom**: Returns wrong property or traverses relationships instead

**Solutions**:
1. Add explicit property patterns in `_build_property_query`
2. Boost PROPERTY intent score in `IntentClassifier`
3. Ensure PROPERTY intent is checked before multi-hop detection

### Missing Entity Matches

**Symptom**: Doesn't recognize entities in the question

**Solutions**:
1. Check schema coverage (all entities in KG JSON?)
2. Lower `similarity_threshold` (default: 0.70)
3. Add entity name variations to schema
4. Check for typos or formatting issues

### Wrong Query Structure

**Symptom**: Generates syntactically correct but semantically wrong queries

**Solutions**:
1. Review debug_info in evaluation results
2. Check which intent was classified
3. Adjust intent classification scores
4. Add specific pattern detection logic

## Code Structure

```
src/cypher_generator_rulebased.py
├── Data Classes
│   ├── SchemaNode
│   ├── SchemaRelationship
│   ├── SchemaMatch
│   └── QueryContext
├── SchemaIndex
│   ├── _parse_schema()
│   ├── _build_search_indices()
│   ├── _identify_categories()
│   └── find_relationship_path()
├── SemanticMatcher
│   ├── find_matches()
│   └── _normalize(), _overlaps()
├── IntentClassifier
│   ├── classify()
│   └── INTENT_PATTERNS, PLURAL_INDICATORS
├── QueryBuilder
│   ├── build_query()
│   ├── _build_lookup_query()
│   ├── _build_neighborhood_query()
│   ├── _build_aggregation_query()
│   ├── _build_path_query()
│   ├── _build_property_query()
│   └── _build_filtering_query()
├── AdvancedQueryBuilder
│   ├── _analyze_patterns()
│   ├── _detect_category()
│   └── _build_multihop_query()
└── CypherGeneratorRuleBased
    ├── __init__()
    ├── generate()
    ├── _check_guardrails()
    └── _enforce_limit()
```

## Future Improvements

### Short Term
- [ ] Add more property patterns (CorrectiveActivities variations)
- [ ] Handle "parts of" queries (CONSISTSOF relationships)
- [ ] Improve "different" queries (better filtering)
- [ ] Add variable name normalization (n, p, q vs a, b, c)

### Medium Term
- [ ] Add confidence scoring for generated queries
- [ ] Implement hybrid fallback to LLM
- [ ] Add query validation against schema
- [ ] Support query parameterization

### Long Term
- [ ] Machine learning for pattern recognition
- [ ] Automatic rule generation from examples
- [ ] Schema-agnostic pattern templates
- [ ] Query optimization and rewriting

## Contributing

To improve the rule-based generator:

1. **Identify patterns**: Look at evaluation failures
2. **Propose rules**: Create clear pattern→query mappings
3. **Test**: Ensure new rules don't break existing matches
4. **Document**: Update this file with new patterns
5. **Benchmark**: Run full evaluation and compare results

## References

- Original implementation: `/home/ubuntu/Uploads/nl2cypher_fixed.py`
- Evaluation results: `runs/rulebased_eval/evaluation_report.md`
- Comparison script: `scripts/compare_generators.py`
- Standalone evaluation: `scripts/evaluate_rulebased.py`

## License

Same as parent project (MIT License)
