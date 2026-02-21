"""Result evaluation for detecting failures and validating concept coverage."""

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from ..execution.neo4j_runner import ExecutionResult
from ..planning.planner import QueryPlan

logger = logging.getLogger(__name__)


@dataclass
class EvaluationResult:
    """Result of evaluating query execution results."""
    success: bool = True
    failure_reason: Optional[str] = None
    failure_category: Optional[str] = None
    concept_family_covered: bool = True
    null_ratio: float = 0.0
    details: Dict[str, Any] = field(default_factory=dict)
    
    @classmethod
    def create_success(cls, details: Optional[Dict] = None) -> "EvaluationResult":
        """Create a success result."""
        return cls(success=True, details=details or {})
    
    @classmethod
    def create_failure(cls, reason: str, category: str, 
                       details: Optional[Dict] = None) -> "EvaluationResult":
        """Create a failure result."""
        return cls(
            success=False,
            failure_reason=reason,
            failure_category=category,
            details=details or {}
        )


class ResultEvaluator:
    """Evaluates query execution results for various failure conditions.
    
    Checks:
    - Empty results
    - Mostly null values
    - Concept family coverage
    """
    
    def __init__(self, null_threshold: float = 0.8):
        """Initialize evaluator.
        
        Args:
            null_threshold: Ratio of nulls above which result is considered failed.
        """
        self.null_threshold = null_threshold
    
    def evaluate(
        self, 
        execution_result: ExecutionResult, 
        plan: Optional[QueryPlan] = None,
        error_type: Optional[str] = None
    ) -> EvaluationResult:
        """Evaluate execution result for failures.
        
        Args:
            execution_result: Result from Neo4j execution.
            plan: Query plan (for concept family checking).
            error_type: Error type if execution failed.
            
        Returns:
            EvaluationResult indicating success or failure type.
        """
        # Check for execution error
        if not execution_result.success:
            return self._evaluate_error(execution_result, error_type)
        
        # Check for empty result
        if execution_result.is_empty:
            logger.info("Evaluation: empty result")
            return EvaluationResult.create_failure(
                reason="Query returned no results",
                category="empty_result"
            )
        
        # Check for mostly nulls
        null_ratio = self._compute_null_ratio(execution_result.records)
        if null_ratio >= self.null_threshold:
            logger.info(f"Evaluation: mostly nulls ({null_ratio:.2%})")
            return EvaluationResult.create_failure(
                reason=f"Query returned mostly null values ({null_ratio:.1%})",
                category="mostly_nulls",
                details={"null_ratio": null_ratio}
            )
        
        # Check concept family coverage
        if plan and plan.expected_label_prefix:
            family_result = self._check_concept_family(execution_result, plan)
            if not family_result.success:
                return family_result
        
        # All checks passed
        logger.info(f"Evaluation: success ({execution_result.record_count} records)")
        return EvaluationResult.create_success({
            "record_count": execution_result.record_count,
            "null_ratio": null_ratio
        })
    
    def _evaluate_error(self, result: ExecutionResult, 
                        error_type: Optional[str]) -> EvaluationResult:
        """Evaluate an execution error."""
        category = error_type or result.error_type or "unknown"
        
        # Map error types to failure categories
        category_map = {
            "syntax_error": "syntax_error",
            "type_error": "type_error",
            "schema_violation": "schema_violation",
            "property_error": "schema_violation",
            "timeout": "timeout",
            "connection_error": "connection_error",
            "auth_error": "auth_error",
        }
        
        mapped_category = category_map.get(category, "unknown")
        
        return EvaluationResult.create_failure(
            reason=result.error or "Execution failed",
            category=mapped_category,
            details={"original_error_type": category}
        )
    
    def _compute_null_ratio(self, records: List[Dict]) -> float:
        """Compute ratio of null values in records."""
        if not records:
            return 0.0
        
        total_values = 0
        null_values = 0
        
        for record in records:
            for value in record.values():
                total_values += 1
                if value is None:
                    null_values += 1
        
        if total_values == 0:
            return 0.0
        
        return null_values / total_values
    
    def _check_concept_family(self, result: ExecutionResult, 
                              plan: QueryPlan) -> EvaluationResult:
        """Check if results contain expected concept family labels.
        
        Uses a lenient check that considers:
        1. Node labels in returned records
        2. Column/key names containing the prefix
        3. Candidate labels from the query plan
        
        Args:
            result: Execution result.
            plan: Query plan with expected_label_prefix.
            
        Returns:
            EvaluationResult indicating if concept family is covered.
        """
        prefix = plan.expected_label_prefix
        if not prefix:
            return EvaluationResult.create_success()
        
        # Check 1: Direct label check in returned nodes
        has_family = result.has_label_prefix(prefix)
        
        # Check 2: Check if column/key names contain the prefix (case-insensitive)
        # This handles cases where query returns properties like "FaultEventDetails"
        if not has_family and result.records:
            prefix_lower = prefix.lower()
            for record in result.records:
                for key in record.keys():
                    if prefix_lower in key.lower():
                        has_family = True
                        logger.debug(f"Concept family found in column name: {key}")
                        break
                if has_family:
                    break
        
        # Check 3: Check if candidate labels include ones with the expected prefix
        # If the plan found labels and query ran successfully with results, trust it
        if not has_family and plan.candidate_labels:
            matching_labels = [l for l in plan.candidate_labels if l.startswith(prefix)]
            if matching_labels and result.record_count > 0:
                # If we have records and the plan included matching labels, 
                # consider this as covered (lenient mode)
                has_family = True
                logger.debug(f"Concept family inferred from plan labels: {matching_labels[:3]}")
        
        if not has_family:
            logger.warning(f"Concept family not covered: expected prefix '{prefix}'")
            return EvaluationResult.create_failure(
                reason=f"Results don't contain expected concept family (prefix: {prefix})",
                category="concept_family_failed",
                details={
                    "expected_prefix": prefix,
                    "found_labels": self._extract_labels(result.records)
                }
            )
        
        result_eval = EvaluationResult.create_success({"concept_family_prefix": prefix})
        result_eval.concept_family_covered = True
        return result_eval
    
    def _extract_labels(self, records: List[Dict]) -> List[str]:
        """Extract all labels from records."""
        labels = set()
        for record in records:
            for value in record.values():
                if isinstance(value, dict) and "labels" in value:
                    labels.update(value["labels"])
        return list(labels)
    
    def check_concept_family_coverage(
        self, 
        records: List[Dict], 
        expected_prefix: str
    ) -> bool:
        """Check if records contain nodes with expected label prefix.
        
        Args:
            records: Query result records.
            expected_prefix: Expected label prefix (e.g., 'Alarm', 'FaultEvent').
            
        Returns:
            True if at least one node has a matching label.
        """
        for record in records:
            for value in record.values():
                if isinstance(value, dict) and "labels" in value:
                    for label in value["labels"]:
                        if label.startswith(expected_prefix):
                            return True
        return False
