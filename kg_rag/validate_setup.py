#!/usr/bin/env python3
"""Validate pipeline setup without requiring live Neo4j connection."""
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

print("=" * 80)
print("NL2Cypher Pipeline - Setup Validation")
print("=" * 80)

# Test 1: Import all modules
print("\n[1/6] Testing module imports...")
try:
    from src.data_loader import DataLoader
    from src.cypher_matcher import CypherMatcher
    from src.result_parser import ResultParser
    from src.checkpoint_manager import CheckpointManager
    print("✓ All core modules imported successfully")
except ImportError as e:
    print(f"✗ Failed to import modules: {e}")
    sys.exit(1)

# Test 2: Test data loader
print("\n[2/6] Testing data loader...")
try:
    loader = DataLoader('/home/ubuntu/nl2cypher_eval_pipeline/test_small.csv')
    df = loader.load()
    print(f"✓ Data loader works: loaded {len(df)} rows")
    print(f"  - Question column: {loader.get_question_col()}")
    print(f"  - Code column: {loader.get_code_col()}")
except Exception as e:
    print(f"✗ Data loader failed: {e}")
    sys.exit(1)

# Test 3: Test Cypher matcher
print("\n[3/6] Testing Cypher matcher...")
try:
    matcher = CypherMatcher()
    
    cypher1 = 'MATCH (n:Person) RETURN n.name LIMIT 10'
    cypher2 = 'MATCH (n:Person) RETURN n.name LIMIT 10;'
    
    result = matcher.compare(cypher1, cypher2)
    
    print(f"✓ Cypher matcher works:")
    print(f"  - Exact match: {result['exact_match']}")
    print(f"  - Normalized match: {result['normalized_match']}")
    print(f"  - Similarity: {result['similarity_score']}")
except Exception as e:
    print(f"✗ Cypher matcher failed: {e}")
    sys.exit(1)

# Test 4: Test result parser
print("\n[4/6] Testing result parser...")
try:
    parser = ResultParser()
    
    # Test with error result
    error_result = {
        'status': 'ERROR',
        'error_message': 'Test error',
        'error_type': 'TestError',
        'records': [],
        'runtime': 0.1,
        'record_count': 0
    }
    
    parsed = parser.parse_result(error_result)
    print(f"✓ Result parser works:")
    print(f"  - Shape signature: {parsed['shape_signature']}")
    print(f"  - Is empty: {parsed['is_empty']}")
except Exception as e:
    print(f"✗ Result parser failed: {e}")
    sys.exit(1)

# Test 5: Test checkpoint manager
print("\n[5/6] Testing checkpoint manager...")
try:
    checkpoint_mgr = CheckpointManager('/tmp/test_checkpoint')
    
    # Test saving checkpoint
    checkpoint_mgr.save_checkpoint(0, 10)
    
    # Test loading checkpoint
    checkpoint = checkpoint_mgr.load_checkpoint()
    
    print(f"✓ Checkpoint manager works:")
    print(f"  - Checkpoint saved and loaded")
    
    # Cleanup
    checkpoint_mgr.clear_checkpoint()
except Exception as e:
    print(f"✗ Checkpoint manager failed: {e}")
    sys.exit(1)

# Test 6: Test OpenAI client
print("\n[6/6] Testing OpenAI client...")
try:
    import os
    from openai import OpenAI
    
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("✗ OPENAI_API_KEY environment variable not set")
        print("  Set it with: export OPENAI_API_KEY='your_api_key_here'")
        sys.exit(1)
    
    client = OpenAI(api_key=api_key)
    # Test with a simple models list call
    models = client.models.list()
    print("✓ OpenAI client initialized successfully")
    print(f"  API key is configured and valid")
except Exception as e:
    print(f"✗ OpenAI client initialization failed: {e}")
    print(f"  Make sure OPENAI_API_KEY environment variable is set correctly")
    sys.exit(1)

print("\n" + "=" * 80)
print("✓ All validation tests passed!")
print("=" * 80)

print("\n" + "=" * 80)
print("NEXT STEPS:")
print("=" * 80)
print("\n1. Ensure Neo4j is running:")
print("   - URI: bolt://localhost:7687")
print("   - Username: neo4j")
print("   - Password: 123456789")
print("   - Database: neo4j")
print("\n   Test connection with:")
print("   python3 -c \"from neo4j import GraphDatabase; \\")
print("   driver = GraphDatabase.driver('bolt://localhost:7687', \\")
print("   auth=('neo4j', '123456789')); driver.verify_connectivity()\"")

print("\n2. Run the pipeline on test data:")
print("   python run_pipeline.py \\")
print("     --input test_small.csv \\")
print("     --outdir runs/test_run")

print("\n3. Check the outputs:")
print("   - runs/test_run/results_full.csv")
print("   - runs/test_run/summary_report.md")
print("   - runs/test_run/error_cases/")

print("\n4. Once validated, run on full dataset:")
print("   python run_pipeline.py \\")
print("     --input /home/ubuntu/Uploads/DistinctQueriesFull.csv \\")
print("     --outdir runs/full_run")

print("\n" + "=" * 80)
