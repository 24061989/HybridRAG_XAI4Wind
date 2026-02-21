"""Unit tests for cypher_matcher module."""
import pytest
from src.cypher_matcher import CypherMatcher


def test_exact_match():
    """Test exact Cypher matching."""
    matcher = CypherMatcher()
    
    cypher1 = "MATCH (n:Person) RETURN n.name LIMIT 10"
    cypher2 = "MATCH (n:Person) RETURN n.name LIMIT 10"
    
    assert matcher.exact_match(cypher1, cypher2)


def test_normalized_match():
    """Test normalized Cypher matching."""
    matcher = CypherMatcher()
    
    cypher1 = "MATCH (n:Person) RETURN n.name LIMIT 10;"
    cypher2 = "MATCH  (n:Person)  RETURN  n.name  LIMIT  10"
    
    assert matcher.normalized_match(cypher1, cypher2)


def test_similarity_score():
    """Test Cypher similarity computation."""
    matcher = CypherMatcher()
    
    # Identical queries
    cypher1 = "MATCH (n:Person) RETURN n.name LIMIT 10"
    cypher2 = "MATCH (n:Person) RETURN n.name LIMIT 10"
    similarity = matcher.compute_similarity(cypher1, cypher2)
    assert similarity == 1.0
    
    # Similar queries
    cypher1 = "MATCH (n:Person) RETURN n.name LIMIT 10"
    cypher2 = "MATCH (n:Person) RETURN n.age LIMIT 10"
    similarity = matcher.compute_similarity(cypher1, cypher2)
    assert 0.5 < similarity < 1.0
    
    # Completely different
    cypher1 = "MATCH (n:Person) RETURN n.name"
    cypher2 = "MATCH (m:Company) WHERE m.revenue > 1000000 RETURN m.name"
    similarity = matcher.compute_similarity(cypher1, cypher2)
    assert similarity < 0.5


def test_normalization():
    """Test Cypher normalization."""
    matcher = CypherMatcher()
    
    cypher = "  MATCH  (n:Person)  WHERE  n.age > 18  RETURN  n.name  ; "
    normalized = matcher.normalize_cypher(cypher)
    
    assert normalized == "MATCH (n:Person) WHERE n.age > 18 RETURN n.name"
    assert not normalized.endswith(';')


def test_compare():
    """Test comprehensive comparison."""
    matcher = CypherMatcher()
    
    expected = "MATCH (n:Person) RETURN n.name LIMIT 10"
    generated = "MATCH (n:Person) RETURN n.name LIMIT 10;"
    
    result = matcher.compare(expected, generated)
    
    assert 'exact_match' in result
    assert 'normalized_match' in result
    assert 'similarity_score' in result
    assert 'diff' in result
    assert result['normalized_match']
