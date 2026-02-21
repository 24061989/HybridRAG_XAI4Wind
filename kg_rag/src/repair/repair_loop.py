"""Main repair loop orchestration.

Implements the 3 critical repair features:
1. Repeated Pattern Detection
2. Unlabeled-Target Fallback
3. Concept-Family Coverage Lock
"""

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from ..config import RepairConfig
from ..cypher.generator import CypherGenerator
from ..cypher.validator import CypherValidator
from ..execution.neo4j_runner import ExecutionResult, Neo4jRunner
from ..planning.planner import QueryPlan
from .pattern_detector import PatternDetector
from .result_evaluator import EvaluationResult, ResultEvaluator

logger = logging.getLogger(__name__)


@dataclass
class AttemptRecord:
    """Record of a single query attempt."""
    attempt: int
    cypher: str
    status: str  # success, empty_result, error, repeated_pattern, etc.
    reason: Optional[str] = None
    record_count: int = 0
    execution_time_ms: float = 0.0
    strategy: str = "initial"  # initial, labeled, unlabeled_target, generic


@dataclass
class RepairResult:
    """Final result from the repair loop."""
    success: bool = False
    final_cypher: Optional[str] = None
    records: List[Dict[str, Any]] = field(default_factory=list)
    record_count: int = 0
    attempts: List[AttemptRecord] = field(default_factory=list)
    failure_breakdown: Dict[str, int] = field(default_factory=dict)
    total_attempts: int = 0
    final_failure_reason: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "success": self.success,
            "final_cypher": self.final_cypher,
            "records": self.records,
            "record_count": self.record_count,
            "attempts": [
                {
                    "attempt": a.attempt,
                    "cypher": a.cypher,
                    "status": a.status,
                    "reason": a.reason,
                    "record_count": a.record_count,
                    "strategy": a.strategy
                }
                for a in self.attempts
            ],
            "failure_breakdown": self.failure_breakdown,
            "total_attempts": self.total_attempts,
            "final_failure_reason": self.final_failure_reason
        }


class RepairLoop:
    """Orchestrates query execution with repair strategies.
    
    Implements:
    1. Repeated Pattern Detection - detects and breaks query loops
    2. Unlabeled-Target Fallback - removes label constraints on failure
    3. Concept-Family Coverage Lock - validates result relevance
    """
    
    def __init__(
        self,
        config: RepairConfig,
        generator: CypherGenerator,
        validator: CypherValidator,
        runner: Neo4jRunner,
        query_limit: int = 100
    ):
        """Initialize repair loop.
        
        Args:
            config: Repair configuration.
            generator: Cypher generator for creating queries.
            validator: Cypher validator.
            runner: Neo4j runner for execution.
            query_limit: Default query limit.
        """
        self.config = config
        self.generator = generator
        self.validator = validator
        self.runner = runner
        self.query_limit = query_limit
        
        self.pattern_detector = PatternDetector()
        self.result_evaluator = ResultEvaluator()
    
    def execute_with_repair(
        self,
        question: str,
        plan: QueryPlan,
        initial_cypher: str
    ) -> RepairResult:
        """Execute query with repair loop.
        
        Args:
            question: Original natural language question.
            plan: Query plan from planner.
            initial_cypher: Initial Cypher query.
            
        Returns:
            RepairResult with final outcome.
        """
        result = RepairResult()
        self.pattern_detector.reset()
        
        current_cypher = initial_cypher
        current_strategy = "initial"
        attempt_num = 0
        
        while attempt_num < self.config.max_repair_attempts:
            attempt_num += 1
            logger.info(f"Attempt {attempt_num}/{self.config.max_repair_attempts} "
                       f"(strategy: {current_strategy})")
            
            # Check for repeated pattern
            if self.config.enable_repeated_pattern_detection:
                if self.pattern_detector.is_repeated(current_cypher):
                    logger.warning("Repeated pattern detected")
                    self._record_failure(result, "repeated_pattern")
                    
                    # Switch to unlabeled-target fallback
                    if (self.config.enable_unlabeled_target_fallback 
                        and current_strategy != "unlabeled_target"
                        and plan.entity_strings):
                        current_cypher = self._generate_unlabeled_target(
                            question, plan
                        )
                        current_strategy = "unlabeled_target"
                        continue
                    else:
                        # Try generic fallback
                        if plan.entity_strings:
                            current_cypher = self._generate_generic_match(plan)
                            current_strategy = "generic"
                            continue
            
            # Register this query pattern
            self.pattern_detector.register_query(current_cypher)
            
            # Validate query
            validation = self.validator.validate(current_cypher)
            if validation.errors:
                logger.warning(f"Validation errors: {validation.errors}")
            
            # Enforce limit
            current_cypher = self.validator.enforce_limit(
                current_cypher, self.query_limit
            )
            
            # Execute query
            exec_result = self.runner.execute(current_cypher)
            
            # Evaluate result
            eval_result = self.result_evaluator.evaluate(
                exec_result, 
                plan=plan if self.config.enable_concept_family_lock else None
            )
            
            # Record attempt
            attempt_record = AttemptRecord(
                attempt=attempt_num,
                cypher=current_cypher,
                status=eval_result.failure_category or "success",
                reason=eval_result.failure_reason,
                record_count=exec_result.record_count,
                execution_time_ms=exec_result.execution_time_ms,
                strategy=current_strategy
            )
            result.attempts.append(attempt_record)
            result.total_attempts = attempt_num
            
            # Check for success
            if eval_result.success:
                result.success = True
                result.final_cypher = current_cypher
                result.records = exec_result.records
                result.record_count = exec_result.record_count
                logger.info(f"Success after {attempt_num} attempts")
                return result
            
            # Record failure type
            self._record_failure(result, eval_result.failure_category)
            
            # Determine repair strategy
            new_cypher, new_strategy = self._select_repair_strategy(
                question=question,
                plan=plan,
                eval_result=eval_result,
                current_strategy=current_strategy
            )
            
            if new_cypher is None:
                logger.warning("No more repair strategies available")
                break
            
            current_cypher = new_cypher
            current_strategy = new_strategy
        
        # All attempts exhausted
        result.final_failure_reason = "Max repair attempts exceeded"
        logger.warning(f"Repair loop failed after {attempt_num} attempts")
        return result
    
    def _select_repair_strategy(
        self,
        question: str,
        plan: QueryPlan,
        eval_result: EvaluationResult,
        current_strategy: str
    ) -> tuple:
        """Select next repair strategy based on failure type.
        
        Returns:
            Tuple of (new_cypher, strategy_name) or (None, None) if no strategy.
        """
        failure_cat = eval_result.failure_category
        
        # Strategy selection based on failure type and current strategy
        if failure_cat in ("empty_result", "concept_family_failed"):
            # Try unlabeled-target if not already tried
            if (self.config.enable_unlabeled_target_fallback 
                and current_strategy not in ("unlabeled_target", "generic")
                and plan.entity_strings):
                cypher = self._generate_unlabeled_target(question, plan)
                return (cypher, "unlabeled_target")
            
            # Try generic match
            if current_strategy != "generic" and plan.entity_strings:
                cypher = self._generate_generic_match(plan)
                return (cypher, "generic")
        
        elif failure_cat == "syntax_error":
            # Re-generate with LLM
            try:
                cypher = self.generator.generate(
                    question, plan, limit=self.query_limit
                )
                return (cypher, "regenerated")
            except Exception as e:
                logger.error(f"Regeneration failed: {e}")
        
        elif failure_cat == "schema_violation":
            # Try unlabeled target to avoid schema issues
            if (self.config.enable_unlabeled_target_fallback 
                and current_strategy != "unlabeled_target"
                and plan.entity_strings):
                cypher = self._generate_unlabeled_target(question, plan)
                return (cypher, "unlabeled_target")
        
        return (None, None)
    
    def _generate_unlabeled_target(
        self, 
        question: str, 
        plan: QueryPlan
    ) -> str:
        """Generate unlabeled-target fallback query."""
        entity = plan.entity_strings[0] if plan.entity_strings else ""
        return self.generator.generate_unlabeled_target(
            question=question,
            plan=plan,
            entity_string=entity,
            limit=self.query_limit
        )
    
    def _generate_generic_match(self, plan: QueryPlan) -> str:
        """Generate generic match using ANY() pattern."""
        entity = plan.entity_strings[0] if plan.entity_strings else ""
        return self.generator.generate_generic_match(
            entity_string=entity,
            relationships=plan.candidate_relationships,
            limit=self.query_limit
        )
    
    def _record_failure(self, result: RepairResult, category: Optional[str]) -> None:
        """Record failure category in breakdown."""
        if category:
            if category not in result.failure_breakdown:
                result.failure_breakdown[category] = 0
            result.failure_breakdown[category] += 1
