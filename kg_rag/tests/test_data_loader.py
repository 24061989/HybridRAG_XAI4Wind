"""Unit tests for data_loader module."""
import pytest
import pandas as pd
import tempfile
import os
from src.data_loader import DataLoader


def test_data_loader_basic():
    """Test basic data loading."""
    # Create temporary CSV
    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
        f.write('question,code\n')
        f.write('"What is X?","MATCH (n) RETURN n LIMIT 5"\n')
        f.write('"What is Y?","MATCH (m) RETURN m LIMIT 10"\n')
        temp_path = f.name
    
    try:
        loader = DataLoader(temp_path)
        df = loader.load()
        
        assert len(df) == 2
        assert 'row_id' in df.columns
        assert 'expected_missing' in df.columns
        assert loader.get_question_col() == 'question'
        assert loader.get_code_col() == 'code'
    finally:
        os.unlink(temp_path)


def test_data_loader_column_detection():
    """Test column detection with different names."""
    # Test with 'query' instead of 'question'
    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
        f.write('query,expected_cypher\n')
        f.write('"What is X?","MATCH (n) RETURN n"\n')
        temp_path = f.name
    
    try:
        loader = DataLoader(temp_path)
        df = loader.load()
        
        assert loader.get_question_col() == 'query'
        assert loader.get_code_col() == 'expected_cypher'
    finally:
        os.unlink(temp_path)


def test_data_loader_missing_expected():
    """Test handling of missing expected Cypher."""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
        f.write('question\n')
        f.write('"What is X?"\n')
        f.write('"What is Y?"\n')
        temp_path = f.name
    
    try:
        loader = DataLoader(temp_path)
        df = loader.load()
        
        assert len(df) == 2
        assert all(df['expected_missing'])
        assert loader.get_code_col() is None
    finally:
        os.unlink(temp_path)
