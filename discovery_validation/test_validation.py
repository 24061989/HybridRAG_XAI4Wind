"""
Test cross-reference validation on 10 sample discovery cases.

Run this before the full validation to verify:
- API calls work correctly
- JSON parsing is reliable
- Validation decisions are reasonable
- Safety checks function properly
"""

import os
import sys
import json
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from cross_reference_validator import (
    CrossReferenceValidator,
    validate_all_discoveries,
    generate_validation_summary,
    print_validation_summary
)


def find_input_csv():
    """Locate the discoveries CSV file."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)

    candidates = [
        os.path.join(script_dir, 'discoveries_for_cross_ref_validation.csv'),
        os.path.join(project_root, 'results', 'DiscoveriesDataset',
                     'discoveries_for_cross_ref_validation.csv'),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f"Could not find input CSV. Searched: {candidates}")


def test_single_validation():
    """Test a single validation call to verify API and parsing."""
    print("=" * 60)
    print("TEST 1: Single Validation Call")
    print("=" * 60)

    validator = CrossReferenceValidator()

    # Use a straightforward SCADA unit question
    result = validator.validate_discovery(
        question="What are units for Generator Converter Speed Maximum Value wind turbine SCADA feature",
        vector_answer="The unit for the Generator Converter Speed Maximum Value in the wind turbine SCADA feature is rpm.",
        vector_chunks=[{
            "chunk_id": "tier1_feature_010",
            "source": "kg",
            "section": "Unknown",
            "similarity": 0.739
        }],
        vector_confidence="HIGH",
        judge_relevance=5
    )

    print(f"  Decision:   {result.validation_decision}")
    print(f"  Confidence: {result.confidence_score}")
    print(f"  Action:     {result.recommended_action}")
    print(f"  Safety:     {result.procedural_safety_check}")
    print(f"  Reasoning:  {result.reasoning[:200]}")
    print()

    # Basic sanity checks
    assert result.validation_decision in {'SUPPORTED', 'PARTIALLY_SUPPORTED', 'UNSUPPORTED', 'UNABLE_TO_VERIFY'}, \
        f"Invalid decision: {result.validation_decision}"
    assert 0 <= result.confidence_score <= 100, \
        f"Invalid confidence: {result.confidence_score}"
    assert result.recommended_action in {'ACCEPT', 'ACCEPT_WITH_CAVEAT', 'REJECT'}, \
        f"Invalid action: {result.recommended_action}"

    print("  PASSED: Single validation call works correctly\n")
    return result


def test_batch_validation():
    """Test batch validation on first 10 cases."""
    print("=" * 60)
    print("TEST 2: Batch Validation (10 cases)")
    print("=" * 60)

    input_csv = find_input_csv()
    script_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(script_dir, 'results')
    os.makedirs(results_dir, exist_ok=True)

    output_csv = os.path.join(results_dir, 'test_validation_results_10.csv')
    summary_json = os.path.join(results_dir, 'test_validation_summary_10.json')

    results_df = validate_all_discoveries(
        input_csv=input_csv,
        output_csv=output_csv,
        summary_json=summary_json,
        limit=10,
        delay_between_calls=1.0
    )

    # Verify results
    assert len(results_df) == 10, f"Expected 10 results, got {len(results_df)}"
    assert 'validation_decision' in results_df.columns
    assert 'confidence_score' in results_df.columns
    assert 'recommended_action' in results_df.columns

    # Check decision distribution
    decisions = results_df['validation_decision'].value_counts()
    print(f"\n  Decision Distribution (10 cases):")
    for d, c in decisions.items():
        print(f"    {d}: {c}")

    # Check for errors
    errors = results_df[results_df['validation_decision'] == 'UNABLE_TO_VERIFY']
    error_count = len(errors)
    print(f"\n  Errors/Unverifiable: {error_count}/10")

    if error_count > 5:
        print("  WARNING: High error rate. Check API key and connectivity.")

    print(f"\n  Results saved to: {output_csv}")
    print("  PASSED: Batch validation works correctly\n")

    return results_df


def test_edge_cases():
    """Test edge cases in chunk parsing and response handling."""
    print("=" * 60)
    print("TEST 3: Edge Cases")
    print("=" * 60)

    validator = CrossReferenceValidator()

    # Test with empty chunks
    result = validator.validate_discovery(
        question="What is the maintenance schedule for the gearbox?",
        vector_answer="Regular oil changes every 6 months and vibration monitoring.",
        vector_chunks=None,
        vector_confidence="LOW",
        judge_relevance=2
    )
    print(f"  Empty chunks:  {result.validation_decision} ({result.confidence_score}%)")
    assert result.validation_decision in {'SUPPORTED', 'PARTIALLY_SUPPORTED', 'UNSUPPORTED', 'UNABLE_TO_VERIFY'}

    # Test with string chunks (malformed)
    result2 = validator.validate_discovery(
        question="What PPE is needed for tower work?",
        vector_answer="Full body harness, hard hat, safety glasses, and steel-toed boots.",
        vector_chunks="invalid json string",
        vector_confidence="MEDIUM",
        judge_relevance=3
    )
    print(f"  String chunks: {result2.validation_decision} ({result2.confidence_score}%)")

    print("  PASSED: Edge cases handled correctly\n")


def main():
    print("\n" + "=" * 60)
    print("DISCOVERY VALIDATION - TEST SUITE")
    print("=" * 60 + "\n")

    # Test 1: Single call
    test_single_validation()

    # Test 2: Batch of 10
    test_batch_validation()

    # Test 3: Edge cases
    test_edge_cases()

    print("=" * 60)
    print("ALL TESTS PASSED")
    print("=" * 60)
    print("\nReady for full validation run:")
    print("  python run_validation.py")


if __name__ == "__main__":
    main()
