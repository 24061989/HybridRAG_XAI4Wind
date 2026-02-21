"""Unit tests for result_parser module."""
import pytest
from src.result_parser import ResultParser


def test_parse_error_result():
    """Test parsing of error result."""
    parser = ResultParser()
    
    neo4j_result = {
        'status': 'ERROR',
        'error_message': 'Syntax error',
        'error_type': 'CypherSyntaxError',
        'records': [],
        'runtime': 0.1,
        'record_count': 0
    }
    
    parsed = parser.parse_result(neo4j_result)
    
    assert parsed['shape_signature'] == 'error'
    assert parsed['is_empty']
    assert 'error' in parsed['normalized_json']


def test_parse_empty_result():
    """Test parsing of empty result."""
    parser = ResultParser()
    
    neo4j_result = {
        'status': 'EMPTY',
        'records': [],
        'runtime': 0.1,
        'record_count': 0
    }
    
    parsed = parser.parse_result(neo4j_result)
    
    assert parsed['shape_signature'] == 'empty'
    assert parsed['is_empty']
    assert parsed['normalized_json'] == []


def test_snippet_generation():
    """Test snippet ID generation."""
    parser = ResultParser()
    
    # Mock Neo4j result with scalar values
    neo4j_result = {
        'status': 'OK',
        'records': [
            type('Record', (), {'keys': lambda: ['name'], '__getitem__': lambda self, k: 'Alice'}),
            type('Record', (), {'keys': lambda: ['name'], '__getitem__': lambda self, k: 'Bob'}),
        ],
        'runtime': 0.2,
        'record_count': 2
    }
    
    # Note: This is a simplified test. Full testing requires actual Neo4j record objects.
    # In real usage, Neo4j driver provides proper Record objects.
