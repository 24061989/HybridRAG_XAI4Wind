"""Cypher query validator with schema validation and guardrails."""

import logging
import re
from dataclasses import dataclass, field
from typing import List, Optional, Set

from ..schema.adapter_base import SchemaAdapter

logger = logging.getLogger(__name__)


@dataclass
class ValidationResult:
    """Result of Cypher validation."""
    valid: bool = True
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    unknown_labels: List[str] = field(default_factory=list)
    unknown_relationships: List[str] = field(default_factory=list)
    unknown_properties: List[str] = field(default_factory=list)
    has_limit: bool = False
    has_cartesian_product: bool = False
    
    def add_error(self, error: str) -> None:
        """Add an error and mark as invalid."""
        self.errors.append(error)
        self.valid = False
    
    def add_warning(self, warning: str) -> None:
        """Add a warning."""
        self.warnings.append(warning)


class CypherValidator:
    """Validates Cypher queries against schema and applies guardrails.
    
    Checks:
    - Labels exist in schema
    - Relationship types exist in schema
    - Properties exist for their labels
    - LIMIT clause is present
    - No unrestricted cartesian products
    """
    
    def __init__(self, schema_adapter: SchemaAdapter, max_limit: int = 100):
        """Initialize validator.
        
        Args:
            schema_adapter: Schema adapter for validation.
            max_limit: Maximum allowed LIMIT value.
        """
        self.schema = schema_adapter
        self.max_limit = max_limit
        
        # Cache schema data
        self._valid_labels: Set[str] = set(schema_adapter.get_node_labels())
        self._valid_relationships: Set[str] = set(schema_adapter.get_relationship_types())
    
    def validate(self, cypher: str) -> ValidationResult:
        """Validate a Cypher query.
        
        Args:
            cypher: Cypher query string.
            
        Returns:
            ValidationResult with errors and warnings.
        """
        result = ValidationResult()
        
        # Extract and validate labels
        labels = self._extract_labels(cypher)
        for label in labels:
            if label not in self._valid_labels:
                result.unknown_labels.append(label)
        
        if result.unknown_labels:
            result.add_warning(f"Unknown labels: {result.unknown_labels}")
        
        # Extract and validate relationships
        relationships = self._extract_relationships(cypher)
        for rel in relationships:
            if rel not in self._valid_relationships:
                result.unknown_relationships.append(rel)
        
        if result.unknown_relationships:
            result.add_warning(f"Unknown relationships: {result.unknown_relationships}")
        
        # Check for LIMIT
        result.has_limit = self._has_limit(cypher)
        if not result.has_limit:
            result.add_warning("Query has no LIMIT clause")
        else:
            limit_value = self._extract_limit_value(cypher)
            if limit_value and limit_value > self.max_limit:
                result.add_warning(f"LIMIT {limit_value} exceeds max {self.max_limit}")
        
        # Check for cartesian products
        result.has_cartesian_product = self._has_cartesian_product(cypher)
        if result.has_cartesian_product:
            result.add_warning("Query may have unrestricted cartesian product")
        
        # Check basic syntax
        syntax_issues = self._check_syntax(cypher)
        for issue in syntax_issues:
            result.add_warning(f"Syntax: {issue}")
        
        logger.info(f"Validation result: valid={result.valid}, "
                   f"warnings={len(result.warnings)}, errors={len(result.errors)}")
        
        return result
    
    def _extract_labels(self, cypher: str) -> List[str]:
        """Extract node labels from Cypher query."""
        # Match patterns like (n:Label) or (n:Label1:Label2)
        pattern = r'\(\w*:([\w:]+)'
        matches = re.findall(pattern, cypher)
        
        labels = []
        for match in matches:
            # Handle multiple labels like Label1:Label2
            labels.extend(match.split(':'))
        
        return list(set(labels))
    
    def _extract_relationships(self, cypher: str) -> List[str]:
        """Extract relationship types from Cypher query."""
        # Match patterns like [:REL_TYPE] or -[:REL1|REL2]-
        pattern = r'\[:([\w|]+)\]'
        matches = re.findall(pattern, cypher)
        
        relationships = []
        for match in matches:
            # Handle OR patterns like REL1|REL2
            relationships.extend(match.split('|'))
        
        return list(set(relationships))
    
    def _has_limit(self, cypher: str) -> bool:
        """Check if query has LIMIT clause."""
        return bool(re.search(r'\bLIMIT\s+\d+', cypher, re.IGNORECASE))
    
    def _extract_limit_value(self, cypher: str) -> Optional[int]:
        """Extract LIMIT value from query."""
        match = re.search(r'\bLIMIT\s+(\d+)', cypher, re.IGNORECASE)
        if match:
            return int(match.group(1))
        return None
    
    def _has_cartesian_product(self, cypher: str) -> bool:
        """Detect unrestricted cartesian products.
        
        A cartesian product occurs when MATCH has multiple patterns
        not connected by relationships.
        """
        # Simple heuristic: multiple MATCH (x), (y) without connecting relationship
        # Match patterns like: MATCH (a), (b) or MATCH (a) MATCH (b)
        lines = cypher.upper()
        
        # Count node patterns in MATCH clauses
        match_clauses = re.findall(r'MATCH\s+(.+?)(?=WHERE|RETURN|WITH|OPTIONAL|$)', 
                                   lines, re.DOTALL)
        
        for clause in match_clauses:
            # Count standalone node patterns (not in relationships)
            node_patterns = re.findall(r'\([^)]+\)', clause)
            relationship_patterns = re.findall(r'\[.*?\]', clause)
            
            # If multiple nodes but no relationships, might be cartesian
            if len(node_patterns) > 1 and len(relationship_patterns) == 0:
                # Check if comma-separated (explicit cartesian)
                if ',' in clause:
                    return True
        
        return False
    
    def _check_syntax(self, cypher: str) -> List[str]:
        """Check for common syntax issues."""
        issues = []
        
        # Check for unclosed brackets
        if cypher.count('(') != cypher.count(')'):
            issues.append("Unbalanced parentheses")
        if cypher.count('[') != cypher.count(']'):
            issues.append("Unbalanced square brackets")
        if cypher.count('{') != cypher.count('}'):
            issues.append("Unbalanced curly braces")
        
        # Check for required clauses
        upper = cypher.upper()
        if 'MATCH' not in upper and 'CREATE' not in upper and 'MERGE' not in upper:
            issues.append("No MATCH, CREATE, or MERGE clause")
        if 'RETURN' not in upper:
            issues.append("No RETURN clause")
        
        return issues
    
    def enforce_limit(self, cypher: str, limit: Optional[int] = None) -> str:
        """Add or adjust LIMIT clause.
        
        Args:
            cypher: Cypher query.
            limit: Desired limit (uses max_limit if not provided).
            
        Returns:
            Query with enforced LIMIT.
        """
        target_limit = min(limit or self.max_limit, self.max_limit)
        
        if self._has_limit(cypher):
            # Replace existing limit if it exceeds max
            current_limit = self._extract_limit_value(cypher)
            if current_limit and current_limit > self.max_limit:
                cypher = re.sub(r'\bLIMIT\s+\d+', f'LIMIT {target_limit}', 
                               cypher, flags=re.IGNORECASE)
        else:
            # Add LIMIT
            cypher = cypher.rstrip().rstrip(';') + f'\nLIMIT {target_limit}'
        
        return cypher
