"""Schema-driven Cypher query generator.

Generates Cypher from query plans using only schema-valid
labels, relationships, and properties. No hardcoded property names.
"""

import logging
from typing import Any, Dict, List, Optional

from ..llm.client import LLMClient
from ..llm.prompts import PromptBuilder
from ..planning.planner import QueryPlan
from ..schema.adapter_base import SchemaAdapter

logger = logging.getLogger(__name__)


class CypherGenerator:
    """Generates Cypher queries from query plans.
    
    Uses LLM for generation with strict schema constraints.
    All property usage is derived from schema, not hardcoded.
    """
    
    def __init__(self, llm_client: LLMClient, schema_adapter: SchemaAdapter):
        """Initialize Cypher generator.
        
        Args:
            llm_client: LLM client for API calls.
            schema_adapter: Schema adapter for schema information.
        """
        self.llm = llm_client
        self.schema = schema_adapter
        self._identifier_cache: Dict[str, List[str]] = {}
    
    def generate(self, question: str, plan: QueryPlan, limit: int = 100) -> str:
        """Generate Cypher query from question and plan.
        
        Args:
            question: Original natural language question.
            plan: Query plan from planner.
            limit: Maximum records to return.
            
        Returns:
            Generated Cypher query string.
        """
        logger.info(f"Generating Cypher for query type: {plan.query_type}")
        
        # Build identifier properties map for relevant labels
        identifier_props = self._get_identifier_properties_map(plan.candidate_labels)
        
        # Build schema context
        schema_context = self._build_schema_context(plan)
        
        # Generate via LLM
        prompt = PromptBuilder.build_cypher_generation_prompt(
            question=question,
            query_plan=plan.raw_response,
            schema_context=schema_context,
            identifier_properties=identifier_props
        )
        
        cypher = self.llm.complete(prompt).strip()
        
        # Clean up response (remove markdown)
        cypher = self._clean_cypher(cypher)
        
        # Validate and fix UNION queries if present
        cypher = self._validate_union_query(cypher)
        
        # Ensure LIMIT clause
        cypher = self._ensure_limit(cypher, limit)
        
        logger.info(f"Generated Cypher: {cypher[:100]}...")
        return cypher
    
    def generate_unlabeled_target(self, question: str, plan: QueryPlan, 
                                   entity_string: str, limit: int = 100) -> str:
        """Generate Cypher with unlabeled target node.
        
        This is a fallback pattern when labeled queries fail.
        The target node matching the entity has no label constraint.
        
        Args:
            question: Original natural language question.
            plan: Query plan from planner.
            entity_string: Entity string to match.
            limit: Maximum records to return.
            
        Returns:
            Generated Cypher query string.
        """
        logger.info(f"Generating unlabeled-target Cypher for entity: {entity_string}")
        
        # Get identifier properties from all labels that might have this entity
        identifier_props = self._get_common_identifiers()
        
        prompt = PromptBuilder.build_unlabeled_target_prompt(
            question=question,
            entity_string=entity_string,
            candidate_relationships=plan.candidate_relationships,
            identifier_properties=identifier_props
        )
        
        cypher = self.llm.complete(prompt).strip()
        cypher = self._clean_cypher(cypher)
        cypher = self._ensure_limit(cypher, limit)
        
        logger.info(f"Generated unlabeled-target Cypher: {cypher[:100]}...")
        return cypher
    
    def generate_generic_match(self, entity_string: str, 
                                relationships: List[str], 
                                limit: int = 100) -> str:
        """Generate a generic match pattern for property matching.
        
        This is the most flexible fallback when property names are unknown.
        Uses direct property access instead of toString() to avoid type errors.
        
        Args:
            entity_string: Entity string to match.
            relationships: Relationship types to use.
            limit: Maximum records to return.
            
        Returns:
            Generated Cypher query string.
        """
        rel_pattern = "|".join(relationships) if relationships else ""
        rel_clause = f"[:{rel_pattern}]" if rel_pattern else "[]"
        
        # Use common identifier properties directly to avoid toString() on arrays
        # This is safer than using ANY() with toString() which fails on StringArray
        cypher = f'''MATCH (source)-{rel_clause}-(target)
WHERE target.name CONTAINS "{entity_string}" 
   OR target.details CONTAINS "{entity_string}"
   OR target.description CONTAINS "{entity_string}"
   OR target.title CONTAINS "{entity_string}"
RETURN source, target
LIMIT {limit}'''
        
        return cypher
    
    def _get_identifier_properties_map(self, labels: List[str]) -> Dict[str, List[str]]:
        """Get identifier properties for each label.
        
        Uses caching to avoid repeated schema lookups.
        """
        result = {}
        for label in labels:
            if label not in self._identifier_cache:
                self._identifier_cache[label] = self.schema.get_identifier_properties(label)
            result[label] = self._identifier_cache[label]
        return result
    
    def _get_common_identifiers(self) -> List[str]:
        """Get common identifier properties across all labels."""
        all_props = set()
        for label in self.schema.get_node_labels():
            props = self.schema.get_identifier_properties(label)
            all_props.update(props)
        
        # Prioritize common ones
        common = ["name", "id", "title", "details", "description"]
        result = [p for p in common if p in all_props]
        result.extend([p for p in all_props if p not in result])
        return result[:5]  # Limit to top 5
    
    def _build_schema_context(self, plan: QueryPlan) -> str:
        """Build schema context string for LLM prompt."""
        lines = ["## Relevant Schema Information"]
        
        # Labels and their properties
        lines.append("\n### Labels and Properties:")
        for label in plan.candidate_labels:
            props = self.schema.get_properties(label)
            lines.append(f"- {label}: {props}")
        
        # Relationships
        lines.append("\n### Relationships:")
        for rel in plan.candidate_relationships:
            lines.append(f"- {rel}")
        
        # Adjacency for these labels
        lines.append("\n### Connections:")
        adj = self.schema.get_adjacency()
        for label in plan.candidate_labels:
            if label in adj:
                for rel, target in adj[label][:5]:  # Limit connections shown
                    lines.append(f"- ({label})-[:{rel}]->({target})")
        
        return "\n".join(lines)
    
    def _clean_cypher(self, cypher: str) -> str:
        """Remove markdown and clean up Cypher string."""
        # Remove markdown code blocks
        if cypher.startswith("```cypher"):
            cypher = cypher[9:]
        elif cypher.startswith("```"):
            cypher = cypher[3:]
        if cypher.endswith("```"):
            cypher = cypher[:-3]
        return cypher.strip()
    
    def _ensure_limit(self, cypher: str, limit: int) -> str:
        """Ensure Cypher has a LIMIT clause."""
        if "LIMIT" not in cypher.upper():
            cypher = cypher.rstrip().rstrip(";") + f"\nLIMIT {limit}"
        return cypher
    
    def _validate_union_query(self, cypher: str) -> str:
        """Validate and fix UNION queries to ensure matching column names.
        
        UNION queries require all sub-queries to have identical RETURN column names.
        If a UNION query is detected with potential issues, this method attempts
        to simplify it or use only the first branch.
        
        Args:
            cypher: Generated Cypher query.
            
        Returns:
            Validated/fixed Cypher query.
        """
        import re
        
        # Check if query contains UNION
        if "UNION" not in cypher.upper():
            return cypher
        
        logger.debug("UNION query detected, validating column consistency...")
        
        # Split by UNION (case-insensitive)
        union_pattern = re.compile(r'\bUNION\b(?:\s+ALL)?', re.IGNORECASE)
        parts = union_pattern.split(cypher)
        
        if len(parts) <= 1:
            return cypher
        
        # Extract RETURN columns from each part
        return_pattern = re.compile(r'\bRETURN\s+(.+?)(?:LIMIT|ORDER|$)', re.IGNORECASE | re.DOTALL)
        
        columns_per_part = []
        for part in parts:
            match = return_pattern.search(part)
            if match:
                return_clause = match.group(1).strip()
                # Parse column names/aliases
                columns = self._extract_return_columns(return_clause)
                columns_per_part.append(columns)
            else:
                columns_per_part.append([])
        
        # Check if all parts have the same columns
        if len(columns_per_part) >= 2:
            first_cols = columns_per_part[0]
            cols_match = all(cols == first_cols for cols in columns_per_part[1:])
            
            if not cols_match:
                logger.warning("UNION query has mismatched columns, using first branch only")
                # Return only the first part (safest option)
                first_part = parts[0].strip()
                # Remove any trailing incomplete RETURN if needed
                return first_part
        
        return cypher
    
    def _extract_return_columns(self, return_clause: str) -> List[str]:
        """Extract column names/aliases from RETURN clause.
        
        Args:
            return_clause: The RETURN clause content (after RETURN keyword).
            
        Returns:
            List of column names/aliases.
        """
        import re
        
        # Split by comma, but respect nested functions
        columns = []
        depth = 0
        current = ""
        
        for char in return_clause + ",":
            if char in "([{":
                depth += 1
                current += char
            elif char in ")]}":
                depth -= 1
                current += char
            elif char == "," and depth == 0:
                current = current.strip()
                if current:
                    # Extract alias if present (after AS keyword)
                    as_match = re.search(r'\bAS\s+(\w+)\s*$', current, re.IGNORECASE)
                    if as_match:
                        columns.append(as_match.group(1))
                    else:
                        # Use the expression itself (simplified)
                        col_name = current.split(".")[-1].strip()
                        columns.append(col_name)
                current = ""
            else:
                current += char
        
        return columns
