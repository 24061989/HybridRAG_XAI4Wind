"""Tests for concept-family coverage lock.

Tests that:
1. Concept family is extracted from question
2. Results are validated against expected family
3. Mismatch triggers appropriate failure
"""

import pytest
from unittest.mock import Mock

from src.execution.neo4j_runner import ExecutionResult
from src.planning.planner import QueryPlan
from src.repair.result_evaluator import ResultEvaluator, EvaluationResult


class TestResultEvaluator:
    """Tests for ResultEvaluator concept family checking."""
    
    @pytest.fixture
    def evaluator(self):
        """Create evaluator instance."""
        return ResultEvaluator(null_threshold=0.8)
    
    @pytest.fixture
    def plan_with_family(self):
        """Create plan with expected label prefix."""
        return QueryPlan(
            query_type="neighborhood",
            concept_families=["alarms"],
            entity_strings=["Yaw System"],
            candidate_labels=["Alarm", "Alarm01", "Alarm02"],
            candidate_relationships=["AFFECTS"],
            expected_label_prefix="Alarm",
            direction_hint="bidirectional",
            raw_response={}
        )
    
    @pytest.fixture
    def plan_without_family(self):
        """Create plan without expected label prefix."""
        return QueryPlan(
            query_type="lookup",
            concept_families=[],
            entity_strings=["Yaw System"],
            candidate_labels=["Component"],
            candidate_relationships=[],
            expected_label_prefix=None,
            direction_hint="bidirectional",
            raw_response={}
        )
    
    def test_evaluate_success_with_matching_family(self, evaluator, plan_with_family):
        """Test success when results contain expected family."""
        exec_result = ExecutionResult(
            success=True,
            records=[
                {
                    "n": {
                        "_type": "node",
                        "id": 1,
                        "labels": ["Alarm01"],
                        "properties": {"description": "Test alarm"}
                    }
                }
            ],
            record_count=1
        )
        
        eval_result = evaluator.evaluate(exec_result, plan=plan_with_family)
        
        assert eval_result.success
        assert eval_result.concept_family_covered
    
    def test_evaluate_failure_without_matching_family(self, evaluator, plan_with_family):
        """Test failure when results don't contain expected family."""
        exec_result = ExecutionResult(
            success=True,
            records=[
                {
                    "n": {
                        "_type": "node",
                        "id": 1,
                        "labels": ["Component"],  # Not Alarm*
                        "properties": {"name": "Some component"}
                    }
                }
            ],
            record_count=1
        )
        
        eval_result = evaluator.evaluate(exec_result, plan=plan_with_family)
        
        assert not eval_result.success
        assert eval_result.failure_category == "concept_family_failed"
    
    def test_evaluate_success_without_family_constraint(self, evaluator, plan_without_family):
        """Test success when no family constraint is set."""
        exec_result = ExecutionResult(
            success=True,
            records=[
                {
                    "n": {
                        "_type": "node",
                        "id": 1,
                        "labels": ["Component"],
                        "properties": {"name": "Test"}
                    }
                }
            ],
            record_count=1
        )
        
        eval_result = evaluator.evaluate(exec_result, plan=plan_without_family)
        
        assert eval_result.success
    
    def test_evaluate_empty_result(self, evaluator, plan_with_family):
        """Test that empty results are detected."""
        exec_result = ExecutionResult(
            success=True,
            records=[],
            record_count=0
        )
        
        eval_result = evaluator.evaluate(exec_result, plan=plan_with_family)
        
        assert not eval_result.success
        assert eval_result.failure_category == "empty_result"
    
    def test_evaluate_execution_error(self, evaluator, plan_with_family):
        """Test that execution errors are properly categorized."""
        exec_result = ExecutionResult(
            success=False,
            records=[],
            record_count=0,
            error="Syntax error",
            error_type="syntax_error"
        )
        
        eval_result = evaluator.evaluate(exec_result, plan=plan_with_family)
        
        assert not eval_result.success
        assert eval_result.failure_category == "syntax_error"
    
    def test_evaluate_mostly_nulls(self, evaluator, plan_without_family):
        """Test that mostly null results are detected."""
        exec_result = ExecutionResult(
            success=True,
            records=[
                {"a": None, "b": None, "c": None, "d": None, "e": "value"},
                {"a": None, "b": None, "c": None, "d": None, "e": None},
            ],
            record_count=2
        )
        
        eval_result = evaluator.evaluate(exec_result, plan=plan_without_family)
        
        assert not eval_result.success
        assert eval_result.failure_category == "mostly_nulls"
    
    def test_check_concept_family_coverage_single_label(self, evaluator):
        """Test concept family check with single matching label."""
        records = [
            {
                "n": {
                    "_type": "node",
                    "labels": ["FaultEvent22"],
                    "properties": {}
                }
            }
        ]
        
        result = evaluator.check_concept_family_coverage(records, "FaultEvent")
        assert result
    
    def test_check_concept_family_coverage_multiple_labels(self, evaluator):
        """Test concept family check with multiple labels."""
        records = [
            {
                "n": {
                    "_type": "node",
                    "labels": ["Component", "System"],
                    "properties": {}
                }
            },
            {
                "m": {
                    "_type": "node",
                    "labels": ["Alarm05"],
                    "properties": {}
                }
            }
        ]
        
        result = evaluator.check_concept_family_coverage(records, "Alarm")
        assert result
    
    def test_check_concept_family_coverage_no_match(self, evaluator):
        """Test concept family check with no matching labels."""
        records = [
            {
                "n": {
                    "_type": "node",
                    "labels": ["Component", "System"],
                    "properties": {}
                }
            }
        ]
        
        result = evaluator.check_concept_family_coverage(records, "Alarm")
        assert not result
    
    def test_check_concept_family_coverage_empty_records(self, evaluator):
        """Test concept family check with empty records."""
        result = evaluator.check_concept_family_coverage([], "Alarm")
        assert not result


class TestExecutionResultHelpers:
    """Tests for ExecutionResult helper methods."""
    
    def test_has_label_true(self):
        """Test has_label returns True when label exists."""
        result = ExecutionResult(
            success=True,
            records=[{
                "n": {
                    "_type": "node",
                    "labels": ["Alarm01", "Event"],
                    "properties": {}
                }
            }],
            record_count=1
        )
        
        assert result.has_label("Alarm01")
        assert result.has_label("Event")
    
    def test_has_label_false(self):
        """Test has_label returns False when label missing."""
        result = ExecutionResult(
            success=True,
            records=[{
                "n": {
                    "_type": "node",
                    "labels": ["Component"],
                    "properties": {}
                }
            }],
            record_count=1
        )
        
        assert not result.has_label("Alarm")
    
    def test_has_label_prefix_true(self):
        """Test has_label_prefix returns True for matching prefix."""
        result = ExecutionResult(
            success=True,
            records=[{
                "n": {
                    "_type": "node",
                    "labels": ["FaultEvent50"],
                    "properties": {}
                }
            }],
            record_count=1
        )
        
        assert result.has_label_prefix("FaultEvent")
        assert result.has_label_prefix("Fault")
    
    def test_has_label_prefix_false(self):
        """Test has_label_prefix returns False for non-matching prefix."""
        result = ExecutionResult(
            success=True,
            records=[{
                "n": {
                    "_type": "node",
                    "labels": ["Component"],
                    "properties": {}
                }
            }],
            record_count=1
        )
        
        assert not result.has_label_prefix("Alarm")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
