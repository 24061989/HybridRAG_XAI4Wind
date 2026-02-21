"""Tests for repeated pattern detection.

Tests that:
1. Normalized hashing detects duplicates
2. Repeated patterns trigger strategy switch
"""

import pytest

from src.repair.pattern_detector import PatternDetector


class TestPatternDetector:
    """Tests for PatternDetector class."""
    
    def test_normalize_query_whitespace(self):
        """Test that whitespace normalization works."""
        detector = PatternDetector()
        
        query1 = "MATCH (n:Label) RETURN n"
        query2 = "MATCH  (n:Label)   RETURN   n"
        query3 = "MATCH\n(n:Label)\nRETURN\nn"
        
        norm1 = detector.normalize_query(query1)
        norm2 = detector.normalize_query(query2)
        norm3 = detector.normalize_query(query3)
        
        assert norm1 == norm2 == norm3
    
    def test_normalize_query_limit_values(self):
        """Test that LIMIT values are normalized."""
        detector = PatternDetector()
        
        query1 = "MATCH (n) RETURN n LIMIT 10"
        query2 = "MATCH (n) RETURN n LIMIT 100"
        query3 = "MATCH (n) RETURN n LIMIT 999"
        
        norm1 = detector.normalize_query(query1)
        norm2 = detector.normalize_query(query2)
        norm3 = detector.normalize_query(query3)
        
        # All should normalize to the same (LIMIT N)
        assert norm1 == norm2 == norm3
        assert "limit n" in norm1.lower()
    
    def test_normalize_query_variable_names(self):
        """Test that variable names are normalized."""
        detector = PatternDetector()
        
        query1 = "MATCH (n:Label) RETURN n"
        query2 = "MATCH (x:Label) RETURN x"
        query3 = "MATCH (myNode:Label) RETURN myNode"
        
        norm1 = detector.normalize_query(query1)
        norm2 = detector.normalize_query(query2)
        norm3 = detector.normalize_query(query3)
        
        # All should have same normalized pattern
        assert norm1 == norm2 == norm3
    
    def test_compute_hash_identical_queries(self):
        """Test that identical queries produce same hash."""
        detector = PatternDetector()
        
        query1 = "MATCH (n:Label) RETURN n LIMIT 10"
        query2 = "MATCH (x:Label) RETURN x LIMIT 50"
        
        hash1 = detector.compute_hash(query1)
        hash2 = detector.compute_hash(query2)
        
        assert hash1 == hash2
    
    def test_compute_hash_different_queries(self):
        """Test that different queries produce different hashes."""
        detector = PatternDetector()
        
        query1 = "MATCH (n:Label1) RETURN n"
        query2 = "MATCH (n:Label2) RETURN n"
        
        hash1 = detector.compute_hash(query1)
        hash2 = detector.compute_hash(query2)
        
        assert hash1 != hash2
    
    def test_is_repeated_first_query(self):
        """Test that first query is not marked as repeated."""
        detector = PatternDetector()
        
        query = "MATCH (n:Label) RETURN n"
        
        assert not detector.is_repeated(query)
    
    def test_is_repeated_after_registration(self):
        """Test that query is repeated after registration."""
        detector = PatternDetector()
        
        query = "MATCH (n:Label) RETURN n"
        
        # First check - not repeated
        assert not detector.is_repeated(query)
        
        # Register
        detector.register_query(query)
        
        # Now check - should be repeated
        assert detector.is_repeated(query)
    
    def test_is_repeated_normalized_variants(self):
        """Test that normalized variants are detected as repeated."""
        detector = PatternDetector()
        
        query1 = "MATCH (n:Label) RETURN n LIMIT 10"
        query2 = "MATCH (x:Label)  RETURN x LIMIT 100"
        
        # Register first variant
        detector.register_query(query1)
        
        # Second variant should be detected as repeated
        assert detector.is_repeated(query2)
    
    def test_register_query_returns_count(self):
        """Test that register_query returns correct count."""
        detector = PatternDetector()
        
        query = "MATCH (n:Label) RETURN n"
        
        count1 = detector.register_query(query)
        count2 = detector.register_query(query)
        count3 = detector.register_query(query)
        
        assert count1 == 1
        assert count2 == 2
        assert count3 == 3
    
    def test_get_repeat_count(self):
        """Test get_repeat_count method."""
        detector = PatternDetector()
        
        query = "MATCH (n:Label) RETURN n"
        
        assert detector.get_repeat_count(query) == 0
        
        detector.register_query(query)
        assert detector.get_repeat_count(query) == 1
        
        detector.register_query(query)
        assert detector.get_repeat_count(query) == 2
    
    def test_reset(self):
        """Test that reset clears all state."""
        detector = PatternDetector()
        
        query = "MATCH (n:Label) RETURN n"
        detector.register_query(query)
        
        assert detector.is_repeated(query)
        
        detector.reset()
        
        assert not detector.is_repeated(query)
        assert detector.get_repeat_count(query) == 0
    
    def test_unique_patterns_count(self):
        """Test unique patterns counting."""
        detector = PatternDetector()
        
        detector.register_query("MATCH (n:Label1) RETURN n")
        detector.register_query("MATCH (n:Label2) RETURN n")
        detector.register_query("MATCH (n:Label1) RETURN n")  # Duplicate
        
        assert detector.get_unique_patterns_count() == 2
    
    def test_total_attempts(self):
        """Test total attempts counting."""
        detector = PatternDetector()
        
        detector.register_query("MATCH (n:Label1) RETURN n")
        detector.register_query("MATCH (n:Label2) RETURN n")
        detector.register_query("MATCH (n:Label1) RETURN n")  # Duplicate
        
        assert detector.get_total_attempts() == 3


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
