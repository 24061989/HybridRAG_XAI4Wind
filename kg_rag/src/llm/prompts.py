"""LLM prompt templates for query planning and Cypher generation."""

from typing import Dict, List, Optional


class PromptBuilder:
    """Builder for LLM prompts used in the NL2Cypher pipeline."""
    
    @staticmethod
    def build_planning_prompt(
        question: str,
        labels: List[str],
        relationships: List[str],
        adjacency_summary: str
    ) -> str:
        """Build prompt for query planning.
        
        Args:
            question: Natural language question.
            labels: Available node labels in schema.
            relationships: Available relationship types in schema.
            adjacency_summary: Summary of label-to-label connections.
            
        Returns:
            Formatted prompt string.
        """
        return f'''You are a Neo4j query planner. Analyze the question and schema to create a query plan.

## Available Node Labels:
{json.dumps(labels, indent=2)}

## Available Relationship Types:
{relationships}

## Schema Adjacency (how labels connect):
{adjacency_summary}

## Question:
"{question}"

## Task:
Analyze this question against the schema and return a JSON object with:

{{
  "query_type": "<one of: lookup, neighborhood, path, aggregation, filtering, enumeration>",
  "concept_families": ["<list of concept families mentioned, e.g., 'alarms', 'fault_events', 'components'>"],
  "entity_strings": ["<exact entity names/values mentioned in question>"],
  "candidate_labels": ["<labels from schema likely relevant to this query>"],
  "candidate_relationships": ["<relationship types from schema likely needed>"],
  "expected_label_prefix": "<if asking for a type of thing, what label prefix to expect, e.g., 'Alarm', 'FaultEvent'>",
  "direction_hint": "<inbound, outbound, or bidirectional>",
  "reasoning": "<brief explanation of your analysis>"
}}

IMPORTANT:
- ONLY use labels and relationships that exist in the schema above
- Do NOT invent or hallucinate labels or relationships
- If unsure about a label, include multiple candidates from the schema
- For entity_strings, extract EXACT text from the question (e.g., "Yaw System" not "yaw system")

Return ONLY valid JSON, no additional text.'''
    
    @staticmethod
    def build_cypher_generation_prompt(
        question: str,
        query_plan: Dict,
        schema_context: str,
        identifier_properties: Dict[str, List[str]]
    ) -> str:
        """Build prompt for Cypher query generation.
        
        Args:
            question: Natural language question.
            query_plan: Query plan from planning step.
            schema_context: Formatted schema information.
            identifier_properties: Map of label to common identifier properties.
            
        Returns:
            Formatted prompt string.
        """
        return f'''You are a Neo4j Cypher query generator. Generate a Cypher query based on the plan.

## Question:
"{question}"

## Query Plan:
{json.dumps(query_plan, indent=2)}

## Schema Context:
{schema_context}

## Known Identifier Properties by Label:
{json.dumps(identifier_properties, indent=2)}

## Task:
Generate a valid Cypher query that answers the question. Follow these rules:

1. ONLY use labels from candidate_labels in the plan
2. ONLY use relationships from candidate_relationships in the plan
3. For entity matching (e.g., finding "Yaw System"):
   - Use identifier properties from the map above if available for the label
   - If no identifier properties known, use pattern: {{name: "value"}} or {{details: "value"}}
   - As last resort, use: ANY(k IN keys(n) WHERE n[k] = "value")
4. Use bidirectional relationship patterns (-[:REL]-) unless direction_hint is specific
5. Include LIMIT clause (default 100)
6. Return meaningful node/relationship data

Return ONLY the Cypher query, no explanation.'''
    
    @staticmethod
    def build_unlabeled_target_prompt(
        question: str,
        entity_string: str,
        candidate_relationships: List[str],
        identifier_properties: List[str]
    ) -> str:
        """Build prompt for unlabeled-target fallback pattern.
        
        Args:
            question: Natural language question.
            entity_string: The entity to match.
            candidate_relationships: Possible relationships to use.
            identifier_properties: Properties to try for matching.
            
        Returns:
            Formatted prompt string.
        """
        return f'''Generate a Cypher query with an UNLABELED target node pattern.

## Question:
"{question}"

## Entity to Match:
"{entity_string}"

## Candidate Relationships:
{candidate_relationships}

## Identifier Properties to Try:
{identifier_properties}

## Task:
Generate a Cypher query where:
1. The source node is returned (what we're searching for)
2. The target node (containing the entity) has NO label specified
3. Use relationship from candidates
4. Match the entity using identifier properties on the unlabeled target

Example pattern:
MATCH (source)-[:AFFECTS]-(target {{name: "Entity Name"}})
RETURN source
LIMIT 100

Return ONLY the Cypher query.'''
    
    @staticmethod
    def build_concept_family_inference_prompt(
        question: str,
        labels: List[str]
    ) -> str:
        """Build prompt to infer concept family from question.
        
        Args:
            question: Natural language question.
            labels: Available labels in schema.
            
        Returns:
            Formatted prompt string.
        """
        return f'''Analyze this question to identify the concept family being requested.

## Question:
"{question}"

## Available Labels:
{json.dumps(labels, indent=2)}

## Task:
Identify if the question is asking for a specific type/family of concepts.
Return JSON:

{{
  "concept_family": "<family name, e.g., 'alarms', 'fault_events', 'components', 'actions', or null if generic>",
  "expected_label_patterns": ["<label prefixes or patterns that should appear in results, e.g., 'Alarm', 'FaultEvent'>"],
  "confidence": "<high, medium, low>"
}}

Return ONLY valid JSON.'''
    
    @staticmethod  
    def build_identifier_inference_prompt(
        label: str,
        properties: List[str],
        sample_values: Optional[Dict] = None
    ) -> str:
        """Build prompt to infer identifier properties for a label.
        
        Args:
            label: Node label to analyze.
            properties: Known properties for this label.
            sample_values: Optional sample property values.
            
        Returns:
            Formatted prompt string.
        """
        context = f"Properties: {properties}"
        if sample_values:
            context += f"\nSample values: {json.dumps(sample_values)}"
            
        return f'''For the Neo4j node label "{label}", identify which properties are likely identifiers (used for matching/lookup).

{context}

## Task:
Return JSON with likely identifier properties in order of preference:

{{
  "identifier_properties": ["<most likely identifier>", "<second choice>", ...],
  "reasoning": "<brief explanation>"
}}

Common identifier property names: name, title, id, code, identifier, details, description

Return ONLY valid JSON.'''


import json
