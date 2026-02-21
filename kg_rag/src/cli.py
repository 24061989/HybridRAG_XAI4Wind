"""Command-line interface for the NL2Cypher pipeline.

Usage:
    python -m src.cli run --config configs/wind_turbine.yaml --question "What alarms affect the Yaw System?"
    python -m src.cli batch --config configs/wind_turbine.yaml --input questions.csv --output results.csv
    python -m src.cli validate --config configs/wind_turbine.yaml
    python -m src.cli test-connection --config configs/wind_turbine.yaml
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Optional

from .batch_processor import BatchProcessor
from .config import load_config, Config
from .cypher.generator import CypherGenerator
from .cypher.validator import CypherValidator
from .execution.neo4j_runner import Neo4jRunner
from .llm.client import LLMClient
from .planning.planner import QueryPlanner
from .repair.repair_loop import RepairLoop
from .schema import create_adapter


def setup_logging(verbose: bool = False) -> None:
    """Configure logging."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )


def run_pipeline(config: Config, question: str) -> dict:
    """Run the full NL2Cypher pipeline.
    
    Args:
        config: Pipeline configuration.
        question: Natural language question.
        
    Returns:
        Pipeline result as dictionary.
    """
    logger = logging.getLogger("nl2cypher.cli")
    
    # Initialize components
    logger.info("Initializing pipeline components...")
    
    # Schema adapter
    schema_adapter = create_adapter(
        source=config.schema_config.source,
        path=config.schema_config.path
    )
    logger.info(f"Schema loaded: {len(schema_adapter.get_node_labels())} labels, "
               f"{len(schema_adapter.get_relationship_types())} relationships")
    
    # LLM client
    llm_client = LLMClient(config.llm)
    
    # Planner
    planner = QueryPlanner(llm_client, schema_adapter)
    
    # Generator
    generator = CypherGenerator(llm_client, schema_adapter)
    
    # Validator
    validator = CypherValidator(schema_adapter, max_limit=config.pipeline.query_limit)
    
    # Neo4j runner
    runner = Neo4jRunner(config.neo4j)
    
    # Repair loop
    repair_loop = RepairLoop(
        config=config.repair,
        generator=generator,
        validator=validator,
        runner=runner,
        query_limit=config.pipeline.query_limit
    )
    
    try:
        # Step 1: Create query plan
        logger.info("Step 1: Creating query plan...")
        plan = planner.create_plan(question)
        logger.info(f"Plan: type={plan.query_type}, labels={plan.candidate_labels}")
        
        # Step 2: Generate initial Cypher
        logger.info("Step 2: Generating Cypher...")
        initial_cypher = generator.generate(
            question=question,
            plan=plan,
            limit=config.pipeline.query_limit
        )
        logger.info(f"Initial Cypher: {initial_cypher[:100]}...")
        
        # Step 3: Execute with repair loop
        logger.info("Step 3: Executing with repair loop...")
        result = repair_loop.execute_with_repair(
            question=question,
            plan=plan,
            initial_cypher=initial_cypher
        )
        
        # Build output
        output = {
            "question": question,
            **result.to_dict(),
            "query_plan": {
                "query_type": plan.query_type,
                "concept_families": plan.concept_families,
                "entity_strings": plan.entity_strings,
                "candidate_labels": plan.candidate_labels,
                "candidate_relationships": plan.candidate_relationships,
                "expected_label_prefix": plan.expected_label_prefix
            }
        }
        
        return output
        
    finally:
        runner.close()


def validate_config(config: Config) -> dict:
    """Validate configuration and schema.
    
    Args:
        config: Pipeline configuration.
        
    Returns:
        Validation result as dictionary.
    """
    result = {"valid": True, "errors": [], "warnings": [], "info": {}}
    
    # Check LLM config
    if not config.llm.api_key:
        result["errors"].append("LLM API key is not set")
        result["valid"] = False
    else:
        result["info"]["llm_model"] = config.llm.model
    
    # Check Neo4j config
    if not config.neo4j.uri:
        result["errors"].append("Neo4j URI is not set")
        result["valid"] = False
    if not config.neo4j.password:
        result["warnings"].append("Neo4j password is not set")
    
    # Check schema
    if not config.schema_config.path:
        result["errors"].append("Schema path is not set")
        result["valid"] = False
    elif not Path(config.schema_config.path).exists():
        result["errors"].append(f"Schema file not found: {config.schema_config.path}")
        result["valid"] = False
    else:
        try:
            adapter = create_adapter(config.schema_config.source, config.schema_config.path)
            result["info"]["labels_count"] = len(adapter.get_node_labels())
            result["info"]["relationships_count"] = len(adapter.get_relationship_types())
            result["info"]["sample_labels"] = adapter.get_node_labels()[:10]
        except Exception as e:
            result["errors"].append(f"Schema parsing failed: {e}")
            result["valid"] = False
    
    return result


def test_connection(config: Config) -> dict:
    """Test Neo4j connection.
    
    Args:
        config: Pipeline configuration.
        
    Returns:
        Connection test result.
    """
    runner = Neo4jRunner(config.neo4j)
    try:
        success = runner.test_connection()
        return {
            "success": success,
            "uri": config.neo4j.uri,
            "user": config.neo4j.user
        }
    except Exception as e:
        return {
            "success": False,
            "error": str(e),
            "uri": config.neo4j.uri,
            "user": config.neo4j.user
        }
    finally:
        runner.close()


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="NL2Cypher Pipeline - Convert natural language to Cypher queries"
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable verbose logging"
    )
    
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    
    # Run command
    run_parser = subparsers.add_parser("run", help="Run the NL2Cypher pipeline")
    run_parser.add_argument(
        "--config", "-c",
        required=True,
        help="Path to configuration YAML file"
    )
    run_parser.add_argument(
        "--question", "-q",
        required=True,
        help="Natural language question"
    )
    run_parser.add_argument(
        "--output", "-o",
        help="Output file path (default: stdout)"
    )
    
    # Validate command
    validate_parser = subparsers.add_parser("validate", help="Validate configuration")
    validate_parser.add_argument(
        "--config", "-c",
        required=True,
        help="Path to configuration YAML file"
    )
    
    # Test connection command
    test_parser = subparsers.add_parser("test-connection", help="Test Neo4j connection")
    test_parser.add_argument(
        "--config", "-c",
        required=True,
        help="Path to configuration YAML file"
    )
    
    # Batch command
    batch_parser = subparsers.add_parser("batch", help="Process multiple questions from a CSV file")
    batch_parser.add_argument(
        "--config", "-c",
        required=True,
        help="Path to configuration YAML file"
    )
    batch_parser.add_argument(
        "--input", "-i",
        required=True,
        help="Path to input CSV file containing questions"
    )
    batch_parser.add_argument(
        "--output", "-o",
        required=True,
        help="Path to output CSV file for results"
    )
    batch_parser.add_argument(
        "--question-column",
        default="question",
        help="Name of the column containing questions (default: 'question')"
    )
    batch_parser.add_argument(
        "--limit", "-n",
        type=int,
        default=None,
        help="Process only the first N questions (useful for testing)"
    )
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        sys.exit(1)
    
    setup_logging(args.verbose)
    
    try:
        # Load configuration
        config = load_config(args.config)
        
        if args.command == "run":
            result = run_pipeline(config, args.question)
            output = json.dumps(result, indent=2, default=str)
            
            if args.output:
                with open(args.output, "w") as f:
                    f.write(output)
                print(f"Output written to {args.output}")
            else:
                print(output)
                
        elif args.command == "validate":
            result = validate_config(config)
            print(json.dumps(result, indent=2))
            sys.exit(0 if result["valid"] else 1)
            
        elif args.command == "test-connection":
            result = test_connection(config)
            print(json.dumps(result, indent=2))
            sys.exit(0 if result["success"] else 1)
        
        elif args.command == "batch":
            processor = BatchProcessor(config)
            summary = processor.process_csv(
                input_path=args.input,
                output_path=args.output,
                question_column=args.question_column,
                limit=args.limit,
                verbose=args.verbose
            )
            summary.print_summary()
            
            # Return non-zero exit code if all queries failed
            if summary.successful_queries == 0 and summary.total_questions > 0:
                sys.exit(1)
            
    except FileNotFoundError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        if args.verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
