"""Cypher comparison and similarity module."""
import re
import difflib
import logging
from typing import Dict, Any, Tuple

logger = logging.getLogger(__name__)


class CypherMatcher:
    """Compare and compute similarity between Cypher queries."""
    
    def __init__(self):
        """Initialize Cypher matcher."""
        pass
    
    def normalize_cypher(self, cypher: str) -> str:
        """Normalize Cypher query for comparison.
        
        Args:
            cypher: Raw Cypher query
        
        Returns:
            Normalized Cypher query
        """
        if not cypher:
            return ""
        
        # Remove trailing semicolon
        cypher = cypher.strip().rstrip(';')
        
        # Normalize whitespace
        cypher = ' '.join(cypher.split())
        
        # Normalize quotes (convert double quotes to single quotes)
        cypher = cypher.replace('"', "'")
        
        # Normalize case for keywords (preserve case for identifiers)
        keywords = [
            'MATCH', 'WHERE', 'RETURN', 'WITH', 'ORDER BY', 'LIMIT', 'SKIP',
            'CREATE', 'MERGE', 'DELETE', 'SET', 'REMOVE', 'OPTIONAL',
            'UNION', 'UNWIND', 'CALL', 'YIELD', 'AS', 'AND', 'OR', 'NOT',
            'IN', 'CONTAINS', 'STARTS WITH', 'ENDS WITH', 'IS NULL', 'IS NOT NULL'
        ]
        
        # Sort keywords by length (longest first) to avoid partial replacements
        keywords.sort(key=len, reverse=True)
        
        for keyword in keywords:
            pattern = re.compile(r'\b' + keyword + r'\b', re.IGNORECASE)
            cypher = pattern.sub(keyword, cypher)
        
        return cypher
    
    def exact_match(self, cypher1: str, cypher2: str) -> bool:
        """Check if two Cypher queries match exactly (raw comparison).
        
        Args:
            cypher1: First Cypher query
            cypher2: Second Cypher query
        
        Returns:
            True if queries match exactly
        """
        return cypher1.strip() == cypher2.strip()
    
    def normalized_match(self, cypher1: str, cypher2: str) -> bool:
        """Check if two Cypher queries match after normalization.
        
        Args:
            cypher1: First Cypher query
            cypher2: Second Cypher query
        
        Returns:
            True if normalized queries match
        """
        norm1 = self.normalize_cypher(cypher1)
        norm2 = self.normalize_cypher(cypher2)
        return norm1 == norm2
    
    def compute_similarity(self, cypher1: str, cypher2: str) -> float:
        """Compute similarity score between two Cypher queries.
        
        Uses a blend of:
        - Token Jaccard similarity
        - Sequence similarity (edit distance)
        
        Args:
            cypher1: First Cypher query
            cypher2: Second Cypher query
        
        Returns:
            Similarity score in [0, 1]
        """
        if not cypher1 or not cypher2:
            return 0.0
        
        # Normalize first
        norm1 = self.normalize_cypher(cypher1)
        norm2 = self.normalize_cypher(cypher2)
        
        # Token Jaccard similarity
        tokens1 = set(self._tokenize(norm1))
        tokens2 = set(self._tokenize(norm2))
        
        if not tokens1 and not tokens2:
            return 1.0
        if not tokens1 or not tokens2:
            return 0.0
        
        jaccard = len(tokens1 & tokens2) / len(tokens1 | tokens2)
        
        # Sequence similarity using SequenceMatcher
        sequence_sim = difflib.SequenceMatcher(None, norm1, norm2).ratio()
        
        # Blend: 60% Jaccard + 40% sequence similarity
        similarity = 0.6 * jaccard + 0.4 * sequence_sim
        
        return round(similarity, 4)
    
    def _tokenize(self, cypher: str) -> list:
        """Tokenize Cypher query.
        
        Args:
            cypher: Cypher query
        
        Returns:
            List of tokens
        """
        # Split by whitespace and special characters
        tokens = re.findall(r'\w+|[^\w\s]', cypher)
        return [t.lower() for t in tokens if t.strip()]
    
    def generate_diff(self, cypher1: str, cypher2: str, context_lines: int = 2) -> str:
        """Generate a compact diff snippet between two Cypher queries.
        
        Args:
            cypher1: First Cypher query (expected)
            cypher2: Second Cypher query (generated)
            context_lines: Number of context lines around differences
        
        Returns:
            Diff snippet as string
        """
        if not cypher1 or not cypher2:
            return "One or both queries are empty"
        
        # Normalize for better diff
        norm1 = self.normalize_cypher(cypher1)
        norm2 = self.normalize_cypher(cypher2)
        
        # Split into words for better granularity
        words1 = norm1.split()
        words2 = norm2.split()
        
        # Generate unified diff
        diff = difflib.unified_diff(
            words1,
            words2,
            fromfile='expected',
            tofile='generated',
            lineterm='',
            n=context_lines
        )
        
        diff_lines = list(diff)
        
        if not diff_lines:
            return "No differences (queries are identical after normalization)"
        
        # Format diff nicely
        result = []
        for line in diff_lines[:20]:  # Limit to first 20 lines
            result.append(line)
        
        if len(diff_lines) > 20:
            result.append(f"... ({len(diff_lines) - 20} more diff lines)")
        
        return '\n'.join(result)
    
    def compare(self, expected: str, generated: str) -> Dict[str, Any]:
        """Comprehensive comparison of two Cypher queries.
        
        Args:
            expected: Expected Cypher query
            generated: Generated Cypher query
        
        Returns:
            Dictionary with comparison results:
                - exact_match: bool
                - normalized_match: bool
                - similarity_score: float
                - diff: str
        """
        return {
            'exact_match': self.exact_match(expected, generated),
            'normalized_match': self.normalized_match(expected, generated),
            'similarity_score': self.compute_similarity(expected, generated),
            'diff': self.generate_diff(expected, generated)
        }
