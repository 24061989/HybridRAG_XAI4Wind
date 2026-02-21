"""LLM-based dynamic query planner.

No hardcoded classification - all decisions are made by the LLM
based on the question and schema context.
"""

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from ..llm.client import LLMClient
from ..llm.prompts import PromptBuilder
from ..schema.adapter_base import SchemaAdapter

logger = logging.getLogger(__name__)


@dataclass
class QueryPlan:
    """Structured query plan from LLM analysis."""
    query_type: str = "lookup"  # lookup, neighborhood, path, aggregation, filtering, enumeration
    concept_families: List[str] = field(default_factory=list)
    entity_strings: List[str] = field(default_factory=list)
    candidate_labels: List[str] = field(default_factory=list)
    candidate_relationships: List[str] = field(default_factory=list)
    expected_label_prefix: Optional[str] = None
    direction_hint: str = "bidirectional"
    reasoning: str = ""
    raw_response: Dict[str, Any] = field(default_factory=dict)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "QueryPlan":
        """Create QueryPlan from dictionary."""
        return cls(
            query_type=data.get("query_type", "lookup"),
            concept_families=data.get("concept_families", []),
            entity_strings=data.get("entity_strings", []),
            candidate_labels=data.get("candidate_labels", []),
            candidate_relationships=data.get("candidate_relationships", []),
            expected_label_prefix=data.get("expected_label_prefix"),
            direction_hint=data.get("direction_hint", "bidirectional"),
            reasoning=data.get("reasoning", ""),
            raw_response=data
        )


class QueryPlanner:
    """LLM-based query planner.
    
    Analyzes natural language questions against the schema
    to produce structured query plans. All classification
    is done dynamically by the LLM - no hardcoded rules.
    """
    
    def __init__(self, llm_client: LLMClient, schema_adapter: SchemaAdapter):
        """Initialize query planner.
        
        Args:
            llm_client: LLM client for API calls.
            schema_adapter: Schema adapter for accessing schema information.
        """
        self.llm = llm_client
        self.schema = schema_adapter
    
    def create_plan(self, question: str) -> QueryPlan:
        """Create a query plan for a natural language question.
        
        The LLM analyzes the question against the schema and returns
        a structured plan with query type, relevant labels/relationships,
        entity strings, and concept families.
        
        Args:
            question: Natural language question.
            
        Returns:
            QueryPlan with analysis results.
        """
        logger.info(f"Creating query plan for: {question}")
        
        # Get schema information
        labels = self.schema.get_node_labels()
        relationships = self.schema.get_relationship_types()
        adjacency_summary = self.schema.get_adjacency_summary()
        
        # Build and send planning prompt
        prompt = PromptBuilder.build_planning_prompt(
            question=question,
            labels=labels,
            relationships=relationships,
            adjacency_summary=adjacency_summary
        )
        
        response = self.llm.complete_json(prompt)
        
        if "error" in response:
            logger.warning(f"LLM returned error: {response}")
            # Return minimal plan on error
            return self._create_fallback_plan(question, labels, relationships)
        
        # Validate that returned labels/relationships exist in schema
        plan = QueryPlan.from_dict(response)
        plan = self._validate_and_filter_plan(plan, labels, relationships)
        
        logger.info(f"Query plan created: type={plan.query_type}, "
                   f"labels={plan.candidate_labels}, rels={plan.candidate_relationships}")
        
        return plan
    
    def _validate_and_filter_plan(self, plan: QueryPlan, 
                                   valid_labels: List[str], 
                                   valid_relationships: List[str]) -> QueryPlan:
        """Validate and filter plan to ensure schema compliance.
        
        Args:
            plan: Query plan from LLM.
            valid_labels: Valid labels from schema.
            valid_relationships: Valid relationships from schema.
            
        Returns:
            Filtered QueryPlan with only valid labels/relationships.
        """
        # Filter candidate labels
        filtered_labels = [l for l in plan.candidate_labels if l in valid_labels]
        if not filtered_labels and plan.candidate_labels:
            # Try fuzzy matching if exact match fails
            for candidate in plan.candidate_labels:
                for valid in valid_labels:
                    if candidate.lower() in valid.lower() or valid.lower() in candidate.lower():
                        filtered_labels.append(valid)
            filtered_labels = list(set(filtered_labels))
        
        # Filter candidate relationships
        filtered_rels = [r for r in plan.candidate_relationships if r in valid_relationships]
        if not filtered_rels and plan.candidate_relationships:
            # Try fuzzy matching
            for candidate in plan.candidate_relationships:
                for valid in valid_relationships:
                    if candidate.lower() == valid.lower():
                        filtered_rels.append(valid)
            filtered_rels = list(set(filtered_rels))
        
        plan.candidate_labels = filtered_labels
        plan.candidate_relationships = filtered_rels
        
        return plan
    
    def _create_fallback_plan(self, question: str, 
                              labels: List[str], 
                              relationships: List[str]) -> QueryPlan:
        """Create a minimal fallback plan when LLM fails.
        
        Uses simple heuristics to extract useful information.
        """
        logger.info("Creating fallback plan")
        
        # Extract quoted strings as potential entities
        import re
        entity_strings = re.findall(r'"([^"]+)"', question)
        
        # Find labels mentioned in question (case-insensitive)
        question_lower = question.lower()
        candidate_labels = [l for l in labels if l.lower() in question_lower]
        
        # Find relationships mentioned
        candidate_rels = [r for r in relationships if r.lower() in question_lower]
        
        return QueryPlan(
            query_type="neighborhood",
            concept_families=[],
            entity_strings=entity_strings,
            candidate_labels=candidate_labels[:5],
            candidate_relationships=candidate_rels[:3] if candidate_rels else relationships[:3],
            direction_hint="bidirectional",
            reasoning="Fallback plan due to LLM error"
        )
    
    def infer_concept_family(self, question: str) -> Dict[str, Any]:
        """Infer concept family from question using LLM.
        
        Args:
            question: Natural language question.
            
        Returns:
            Dictionary with concept_family, expected_label_patterns, confidence.
        """
        labels = self.schema.get_node_labels()
        prompt = PromptBuilder.build_concept_family_inference_prompt(question, labels)
        
        response = self.llm.complete_json(prompt)
        
        if "error" in response:
            return {"concept_family": None, "expected_label_patterns": [], "confidence": "low"}
        
        return response
    
    def infer_identifier_properties(self, label: str) -> List[str]:
        """Infer likely identifier properties for a label.
        
        First checks schema for common identifiers, then uses LLM if needed.
        
        Args:
            label: Node label to analyze.
            
        Returns:
            List of likely identifier property names.
        """
        # First try schema-based inference
        schema_identifiers = self.schema.get_identifier_properties(label)
        if schema_identifiers:
            return schema_identifiers
        
        # Use LLM for inference
        properties = self.schema.get_properties(label)
        if not properties:
            return ["name", "id"]  # Generic fallback
        
        prompt = PromptBuilder.build_identifier_inference_prompt(label, properties)
        response = self.llm.complete_json(prompt)
        
        if "identifier_properties" in response:
            return response["identifier_properties"]
        
        return ["name", "id"]  # Generic fallback
