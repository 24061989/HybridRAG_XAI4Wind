"""Batch processing module for NL2Cypher pipeline.

Processes multiple questions from a CSV file and outputs results with detailed metrics.
"""

import csv
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import Config
from .cypher.generator import CypherGenerator
from .cypher.validator import CypherValidator
from .execution.neo4j_runner import Neo4jRunner
from .llm.client import LLMClient
from .planning.planner import QueryPlanner
from .repair.repair_loop import RepairLoop
from .schema import create_adapter


logger = logging.getLogger("nl2cypher.batch")


@dataclass
class BatchResult:
    """Result of processing a single question in batch mode."""
    question: str
    final_cypher: str = ""
    record_count: int = 0
    success: bool = False
    attempts: int = 0
    failure_reasons: List[str] = field(default_factory=list)
    execution_time_ms: float = 0.0
    matched_labels: List[str] = field(default_factory=list)
    matched_relationships: List[str] = field(default_factory=list)
    query_type: str = ""
    concept_families: List[str] = field(default_factory=list)
    error_message: str = ""
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for CSV output."""
        return {
            "final_cypher": self.final_cypher,
            "record_count": self.record_count,
            "success": self.success,
            "attempts": self.attempts,
            "failure_reasons": "; ".join(self.failure_reasons) if self.failure_reasons else "",
            "execution_time_ms": round(self.execution_time_ms, 2),
            "matched_labels": ", ".join(self.matched_labels) if self.matched_labels else "",
            "matched_relationships": ", ".join(self.matched_relationships) if self.matched_relationships else "",
            "query_type": self.query_type,
            "concept_families": ", ".join(self.concept_families) if self.concept_families else "",
            "error_message": self.error_message
        }


@dataclass
class BatchSummary:
    """Summary statistics for batch processing."""
    total_questions: int = 0
    successful_queries: int = 0
    failed_queries: int = 0
    total_execution_time_ms: float = 0.0
    failure_breakdown: Dict[str, int] = field(default_factory=dict)
    
    @property
    def average_execution_time_ms(self) -> float:
        if self.total_questions == 0:
            return 0.0
        return self.total_execution_time_ms / self.total_questions
    
    def add_failure_reason(self, reason: str) -> None:
        """Track failure reason in breakdown."""
        key = reason[:50] if len(reason) > 50 else reason  # Truncate long reasons
        self.failure_breakdown[key] = self.failure_breakdown.get(key, 0) + 1
    
    def print_summary(self) -> None:
        """Print summary to console."""
        print("\n" + "=" * 60)
        print("BATCH PROCESSING SUMMARY")
        print("=" * 60)
        print(f"Total questions processed: {self.total_questions}")
        print(f"Successful queries:        {self.successful_queries} ({self.success_rate:.1f}%)")
        print(f"Failed queries:            {self.failed_queries} ({self.failure_rate:.1f}%)")
        print(f"Average execution time:    {self.average_execution_time_ms:.2f} ms")
        print(f"Total execution time:      {self.total_execution_time_ms / 1000:.2f} s")
        
        if self.failure_breakdown:
            print("\nFailure breakdown:")
            for reason, count in sorted(self.failure_breakdown.items(), key=lambda x: -x[1]):
                print(f"  - {reason}: {count}")
        print("=" * 60)
    
    @property
    def success_rate(self) -> float:
        if self.total_questions == 0:
            return 0.0
        return (self.successful_queries / self.total_questions) * 100
    
    @property
    def failure_rate(self) -> float:
        if self.total_questions == 0:
            return 0.0
        return (self.failed_queries / self.total_questions) * 100


class BatchProcessor:
    """Process multiple questions in batch mode."""
    
    def __init__(self, config: Config):
        """Initialize batch processor with configuration.
        
        Args:
            config: Pipeline configuration.
        """
        self.config = config
        self._components_initialized = False
        
    def _init_components(self) -> None:
        """Initialize pipeline components (lazily)."""
        if self._components_initialized:
            return
            
        logger.info("Initializing pipeline components...")
        
        # Schema adapter
        self.schema_adapter = create_adapter(
            source=self.config.schema_config.source,
            path=self.config.schema_config.path
        )
        logger.info(f"Schema loaded: {len(self.schema_adapter.get_node_labels())} labels, "
                   f"{len(self.schema_adapter.get_relationship_types())} relationships")
        
        # LLM client
        self.llm_client = LLMClient(self.config.llm)
        
        # Planner
        self.planner = QueryPlanner(self.llm_client, self.schema_adapter)
        
        # Generator
        self.generator = CypherGenerator(self.llm_client, self.schema_adapter)
        
        # Validator
        self.validator = CypherValidator(self.schema_adapter, max_limit=self.config.pipeline.query_limit)
        
        # Neo4j runner
        self.runner = Neo4jRunner(self.config.neo4j)
        
        # Repair loop
        self.repair_loop = RepairLoop(
            config=self.config.repair,
            generator=self.generator,
            validator=self.validator,
            runner=self.runner,
            query_limit=self.config.pipeline.query_limit
        )
        
        self._components_initialized = True
    
    def _cleanup(self) -> None:
        """Clean up resources."""
        if self._components_initialized and hasattr(self, 'runner'):
            self.runner.close()
    
    def process_single_question(self, question: str) -> BatchResult:
        """Process a single question and return detailed result.
        
        Args:
            question: Natural language question.
            
        Returns:
            BatchResult with all metrics.
        """
        result = BatchResult(question=question)
        start_time = time.time()
        
        try:
            # Step 1: Create query plan
            plan = self.planner.create_plan(question)
            result.query_type = plan.query_type
            result.concept_families = list(plan.concept_families) if plan.concept_families else []
            result.matched_labels = plan.candidate_labels if plan.candidate_labels else []
            result.matched_relationships = plan.candidate_relationships if plan.candidate_relationships else []
            
            # Step 2: Generate initial Cypher
            initial_cypher = self.generator.generate(
                question=question,
                plan=plan,
                limit=self.config.pipeline.query_limit
            )
            
            # Step 3: Execute with repair loop
            repair_result = self.repair_loop.execute_with_repair(
                question=question,
                plan=plan,
                initial_cypher=initial_cypher
            )
            
            # Extract results
            result.final_cypher = repair_result.final_cypher
            result.record_count = repair_result.record_count
            result.success = repair_result.success
            result.attempts = repair_result.total_attempts
            
            # Extract failure reasons from attempts and breakdown
            failure_reasons = []
            # Add reasons from individual attempts
            for attempt in repair_result.attempts:
                if attempt.reason and attempt.status != "success":
                    failure_reasons.append(f"{attempt.strategy}: {attempt.reason}")
            # Add failure categories from breakdown
            for category, count in repair_result.failure_breakdown.items():
                if category not in [r.split(":")[0] for r in failure_reasons]:
                    failure_reasons.append(f"{category} ({count}x)")
            # Add final failure reason if present
            if repair_result.final_failure_reason:
                failure_reasons.append(repair_result.final_failure_reason)
            result.failure_reasons = failure_reasons
            
        except Exception as e:
            result.success = False
            result.error_message = str(e)
            result.failure_reasons = [f"Exception: {type(e).__name__}: {str(e)[:100]}"]
            logger.error(f"Error processing question: {e}")
        
        result.execution_time_ms = (time.time() - start_time) * 1000
        return result
    
    def process_csv(
        self,
        input_path: str,
        output_path: str,
        question_column: str = "question",
        limit: Optional[int] = None,
        verbose: bool = False
    ) -> BatchSummary:
        """Process all questions from a CSV file.
        
        Args:
            input_path: Path to input CSV file.
            output_path: Path to output CSV file.
            question_column: Name of column containing questions.
            limit: Optional limit on number of questions to process.
            verbose: Whether to show verbose output.
            
        Returns:
            BatchSummary with statistics.
        """
        # Read input CSV
        input_path = Path(input_path)
        if not input_path.exists():
            raise FileNotFoundError(f"Input file not found: {input_path}")
        
        # Read with pandas for better CSV handling
        try:
            import pandas as pd
            df = pd.read_csv(input_path)
        except ImportError:
            # Fallback to csv module
            with open(input_path, 'r', newline='', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                rows = list(reader)
                df = None
        
        if df is not None:
            if question_column not in df.columns:
                raise ValueError(f"Column '{question_column}' not found in CSV. Available: {list(df.columns)}")
            questions = df[question_column].tolist()
            original_columns = list(df.columns)
            original_data = df.to_dict('records')
        else:
            if question_column not in rows[0]:
                raise ValueError(f"Column '{question_column}' not found in CSV. Available: {list(rows[0].keys())}")
            questions = [row[question_column] for row in rows]
            original_columns = list(rows[0].keys())
            original_data = rows
        
        # Apply limit
        if limit is not None:
            questions = questions[:limit]
            original_data = original_data[:limit]
        
        total = len(questions)
        logger.info(f"Processing {total} questions from {input_path}")
        
        # Initialize components
        self._init_components()
        
        # Process questions
        summary = BatchSummary(total_questions=total)
        results = []
        
        try:
            for idx, question in enumerate(questions, 1):
                # Progress logging
                logger.info(f"Processing question {idx}/{total}...")
                if verbose:
                    print(f"[{idx}/{total}] {question[:60]}...")
                
                # Skip empty questions
                if not question or (isinstance(question, float) and str(question) == 'nan'):
                    logger.warning(f"Skipping empty question at index {idx}")
                    result = BatchResult(
                        question="",
                        success=False,
                        error_message="Empty question"
                    )
                else:
                    result = self.process_single_question(str(question))
                
                results.append(result)
                
                # Update summary
                summary.total_execution_time_ms += result.execution_time_ms
                if result.success:
                    summary.successful_queries += 1
                else:
                    summary.failed_queries += 1
                    for reason in result.failure_reasons:
                        summary.add_failure_reason(reason)
        
        finally:
            self._cleanup()
        
        # Write output CSV
        self._write_output_csv(output_path, original_data, original_columns, results)
        
        logger.info(f"Results written to {output_path}")
        return summary
    
    def _write_output_csv(
        self,
        output_path: str,
        original_data: List[Dict],
        original_columns: List[str],
        results: List[BatchResult]
    ) -> None:
        """Write results to output CSV.
        
        Args:
            output_path: Path to output file.
            original_data: Original rows from input CSV.
            original_columns: Column names from input CSV.
            results: Batch processing results.
        """
        # Define new columns
        new_columns = [
            "final_cypher",
            "record_count",
            "success",
            "attempts",
            "failure_reasons",
            "execution_time_ms",
            "matched_labels",
            "matched_relationships",
            "query_type",
            "concept_families",
            "error_message"
        ]
        
        all_columns = original_columns + new_columns
        
        with open(output_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=all_columns)
            writer.writeheader()
            
            for orig_row, result in zip(original_data, results):
                row = dict(orig_row)
                row.update(result.to_dict())
                writer.writerow(row)
