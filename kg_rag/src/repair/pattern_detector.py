"""Repeated pattern detection for anti-loop protection.

Detects when the repair loop is generating the same queries repeatedly,
which indicates getting stuck in a loop.
"""

import hashlib
import logging
import re
from typing import Dict, Set

logger = logging.getLogger(__name__)


class PatternDetector:
    """Detects repeated query patterns to prevent infinite loops.
    
    Normalizes Cypher queries and uses hashing to detect when
    the same pattern is being attempted multiple times.
    """
    
    def __init__(self):
        """Initialize pattern detector."""
        self._seen_hashes: Set[str] = set()
        self._query_history: Dict[str, int] = {}  # hash -> count
    
    def normalize_query(self, cypher: str) -> str:
        """Normalize a Cypher query for comparison.
        
        Normalization:
        - Lowercase
        - Normalize whitespace
        - Replace LIMIT values with placeholder
        - Normalize variable names throughout the query
        - Remove comments
        
        Args:
            cypher: Raw Cypher query.
            
        Returns:
            Normalized query string.
        """
        normalized = cypher.strip()
        
        # Remove comments
        normalized = re.sub(r'//.*$', '', normalized, flags=re.MULTILINE)
        normalized = re.sub(r'/\*.*?\*/', '', normalized, flags=re.DOTALL)
        
        # Normalize whitespace
        normalized = re.sub(r'\s+', ' ', normalized)
        normalized = normalized.strip()
        
        # Lowercase
        normalized = normalized.lower()
        
        # Normalize LIMIT values
        normalized = re.sub(r'limit\s+\d+', 'limit N', normalized)
        
        # Normalize SKIP values
        normalized = re.sub(r'skip\s+\d+', 'skip N', normalized)
        
        # Extract and normalize variable names
        # Find all variable bindings in patterns like (var:Label) or (var)
        var_pattern = r'\(([a-z_][a-z0-9_]*)(?::|{|\))'
        var_matches = re.findall(var_pattern, normalized)
        
        # Also find relationship variables [var:TYPE]
        rel_var_pattern = r'\[([a-z_][a-z0-9_]*)(?::|])'
        rel_var_matches = re.findall(rel_var_pattern, normalized)
        
        # Build replacement map
        all_vars = list(set(var_matches + rel_var_matches))
        var_map = {v: f'v{i}' for i, v in enumerate(sorted(all_vars))}
        
        # Replace all variable occurrences
        for old_var, new_var in var_map.items():
            # Replace in patterns
            normalized = re.sub(rf'\(({old_var}):', f'({new_var}:', normalized)
            normalized = re.sub(rf'\(({old_var})\)', f'({new_var})', normalized)
            normalized = re.sub(rf'\(({old_var})\{{', f'({new_var}){{', normalized)
            normalized = re.sub(rf'\[({old_var}):', f'[{new_var}:', normalized)
            normalized = re.sub(rf'\[({old_var})\]', f'[{new_var}]', normalized)
            # Replace standalone variable references (e.g., in RETURN, WHERE)
            normalized = re.sub(rf'\b{old_var}\b', new_var, normalized)
        
        return normalized
    
    def compute_hash(self, cypher: str) -> str:
        """Compute hash of normalized query.
        
        Args:
            cypher: Cypher query (will be normalized).
            
        Returns:
            Hash string of normalized query.
        """
        normalized = self.normalize_query(cypher)
        return hashlib.md5(normalized.encode()).hexdigest()
    
    def is_repeated(self, cypher: str) -> bool:
        """Check if this query pattern has been seen before.
        
        Args:
            cypher: Cypher query to check.
            
        Returns:
            True if this pattern was already attempted.
        """
        query_hash = self.compute_hash(cypher)
        return query_hash in self._seen_hashes
    
    def register_query(self, cypher: str) -> int:
        """Register a query as attempted.
        
        Args:
            cypher: Cypher query that was attempted.
            
        Returns:
            Number of times this pattern has been seen (including this one).
        """
        query_hash = self.compute_hash(cypher)
        self._seen_hashes.add(query_hash)
        
        if query_hash not in self._query_history:
            self._query_history[query_hash] = 0
        self._query_history[query_hash] += 1
        
        count = self._query_history[query_hash]
        if count > 1:
            logger.warning(f"Repeated pattern detected (count={count}): {cypher[:50]}...")
        
        return count
    
    def get_repeat_count(self, cypher: str) -> int:
        """Get how many times a query pattern has been seen.
        
        Args:
            cypher: Cypher query to check.
            
        Returns:
            Number of times this pattern has been registered.
        """
        query_hash = self.compute_hash(cypher)
        return self._query_history.get(query_hash, 0)
    
    def reset(self) -> None:
        """Reset the detector state."""
        self._seen_hashes.clear()
        self._query_history.clear()
    
    def get_unique_patterns_count(self) -> int:
        """Get count of unique patterns attempted."""
        return len(self._seen_hashes)
    
    def get_total_attempts(self) -> int:
        """Get total number of query attempts."""
        return sum(self._query_history.values())
