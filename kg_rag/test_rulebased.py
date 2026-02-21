#!/usr/bin/env python3
"""Quick test script for rule-based generator."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.cypher_generator_rulebased import CypherGeneratorRuleBased

# Test questions from the dataset
test_cases = [
    ("What are some important details for the Transformer subsystem of the wind turbine?", 
     'MATCH(n{name:"Transformer"}) RETURN n'),
    
    ("What alarms affect the wind turbine's Transformer?", 
     'MATCH(n)-[:AFFECTS]-(p{name:"Transformer"}) RETURN n'),
    
    ("What fault events affect the wind turbine Transformer subsystem?", 
     'MATCH(n:FaultEvents)-[:TYPE]-(p)-[:AFFECTS]-(q{name:"Transformer"}) RETURN p'),
    
    ("Show all specific preventive actions for Transformer of the wind turbine",
     'MATCH(n:Preventive)-[:ACTION]-(p)-[:FOR]-(q{name:"Transformer"}) RETURN p'),
    
    ("What are general corrective activities for the Transformer subsystem of the wind turbine?",
     'MATCH(n{name:"Transformer"}) RETURN n.CorrectiveActivities'),
]

def normalize_cypher(cypher: str) -> str:
    """Normalize Cypher for comparison."""
    import re
    normalized = re.sub(r'\s+', ' ', cypher.strip())
    normalized = re.sub(r'\s*LIMIT\s+\d+\s*', '', normalized, flags=re.IGNORECASE)
    return normalized.upper()

def main():
    print("Initializing rule-based generator...")
    
    generator = CypherGeneratorRuleBased(
        kg_json_path="/home/ubuntu/Uploads/CompleteKG_XAI4Wind_v1.json",
        similarity_threshold=0.70,
        default_limit=50,
        enforce_limit=False  # Don't enforce limit for testing
    )
    
    print("\nRunning test cases...\n")
    print("="*100)
    
    matches = 0
    total = len(test_cases)
    
    for i, (question, expected) in enumerate(test_cases, 1):
        print(f"\n[Test {i}/{total}]")
        print(f"Question: {question}")
        print(f"Expected: {expected}")
        
        result = generator.generate(question)
        generated = result['cypher']
        
        print(f"Generated: {generated}")
        print(f"Status: {result['status']}")
        
        # Normalize and compare
        expected_norm = normalize_cypher(expected)
        generated_norm = normalize_cypher(generated)
        
        is_match = expected_norm == generated_norm
        
        if is_match:
            matches += 1
            print("✓ MATCH")
        else:
            print("✗ DIFFER")
            print(f"  Expected (normalized): {expected_norm}")
            print(f"  Generated (normalized): {generated_norm}")
        
        if result.get('debug_info'):
            print(f"Debug info: {result['debug_info']}")
        
        print("-"*100)
    
    print(f"\n{'='*100}")
    print(f"Results: {matches}/{total} matches ({matches/total*100:.1f}%)")
    print(f"{'='*100}")

if __name__ == '__main__':
    main()
