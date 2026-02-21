#!/usr/bin/env python3
"""Script to compare LLM-based and rule-based Cypher generators.

This script runs both generators on the same dataset and generates
detailed comparison metrics including:
- Exact match rates (against expected Cypher)
- Normalized match rates
- Similarity scores
- Performance metrics
- Error analysis
"""

import sys
import os
import argparse
import logging
import time
import json
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, List

import pandas as pd
import yaml
from difflib import SequenceMatcher

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.llm_client import LLMClient
from src.cypher_generator import CypherGenerator
from src.cypher_generator_rulebased import CypherGeneratorRuleBased
from src.cypher_matcher import CypherMatcher
from src.data_loader import DataLoader
from src.neo4j_executor import Neo4jExecutor

logger = logging.getLogger(__name__)


def setup_logging(log_level: str = "INFO"):
    """Setup logging configuration."""
    log_format = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format=log_format,
        handlers=[logging.StreamHandler(sys.stdout)]
    )


def normalize_cypher(cypher: str) -> str:
    """Normalize Cypher query for comparison."""
    import re
    # Remove extra whitespace
    normalized = re.sub(r'\s+', ' ', cypher.strip())
    # Remove LIMIT clauses for comparison
    normalized = re.sub(r'\s*LIMIT\s+\d+\s*', '', normalized, flags=re.IGNORECASE)
    return normalized


def compare_cypher_queries(expected: str, generated: str, matcher: CypherMatcher) -> Dict[str, Any]:
    """Compare two Cypher queries."""
    comparison = matcher.compare(expected, generated)
    
    # Add additional metrics
    comparison['expected_normalized'] = normalize_cypher(expected)
    comparison['generated_normalized'] = normalize_cypher(generated)
    comparison['normalized_match'] = (
        comparison['expected_normalized'].upper() == 
        comparison['generated_normalized'].upper()
    )
    
    return comparison


def run_comparison(csv_path: str,
                   config_path: str,
                   output_dir: str,
                   max_rows: int = None) -> Dict[str, Any]:
    """Run comparison between LLM and rule-based generators.
    
    Args:
        csv_path: Path to input CSV file
        config_path: Path to configuration file
        output_dir: Output directory for results
        max_rows: Maximum number of rows to process (None for all)
    
    Returns:
        Dictionary with comparison results
    """
    # Load configuration
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Override with environment variables
    if 'NEO4J_PASSWORD' in os.environ:
        config['neo4j']['password'] = os.environ['NEO4J_PASSWORD']
    
    # Initialize OpenAI LLM client
    client = LLMClient()
    logger.info("OpenAI LLM client initialized")
    
    # Initialize Neo4j executor for schema
    neo4j_executor = Neo4jExecutor(
        uri=config['neo4j']['uri'],
        username=config['neo4j']['username'],
        password=config['neo4j']['password'],
        database=config['neo4j'].get('database', 'neo4j')
    )
    
    logger.info("Fetching Neo4j schema...")
    schema = neo4j_executor.fetch_schema()
    logger.info(f"Schema fetched: {len(schema.get('node_labels', []))} node labels")
    
    # Initialize LLM generator
    logger.info("Initializing LLM generator...")
    llm_generator = CypherGenerator(
        client=client,
        model=config.get('llm_model', 'gpt-4'),
        prompt_template=config.get('prompts', {}).get('cypher_generation'),
        default_limit=config.get('cypher_generation', {}).get('default_limit', 50),
        enforce_limit=config.get('cypher_generation', {}).get('enforce_limit', True),
        temperature=0.0
    )
    llm_generator.set_schema(schema)
    
    # Initialize rule-based generator
    logger.info("Initializing rule-based generator...")
    rulebased_config = config.get('cypher_generation', {}).get('rulebased', {})
    kg_json_path = rulebased_config.get('kg_json_path')
    
    if not kg_json_path:
        raise ValueError("kg_json_path must be specified in config for rule-based generation")
    
    rulebased_generator = CypherGeneratorRuleBased(
        kg_json_path=kg_json_path,
        similarity_threshold=rulebased_config.get('similarity_threshold', 0.70),
        default_limit=config.get('cypher_generation', {}).get('default_limit', 50),
        enforce_limit=config.get('cypher_generation', {}).get('enforce_limit', True)
    )
    
    # Initialize Cypher matcher
    matcher = CypherMatcher()
    
    # Load data
    logger.info(f"Loading data from {csv_path}...")
    loader = DataLoader(csv_path)
    df = loader.load()
    
    question_col = loader.get_question_col()
    code_col = loader.get_code_col()
    
    if max_rows:
        df = df.head(max_rows)
        logger.info(f"Processing first {max_rows} rows")
    
    # Process each row
    total_rows = len(df)
    results = []
    
    logger.info(f"Processing {total_rows} rows...")
    
    for idx in range(total_rows):
        row = df.iloc[idx]
        question = row[question_col]
        expected_cypher = row[code_col] if code_col and not row['expected_missing'] else None
        
        logger.info(f"\n{'='*80}")
        logger.info(f"Row {idx+1}/{total_rows}")
        logger.info(f"Question: {question[:80]}...")
        
        result = {
            'row_id': row['row_id'],
            'question': question,
            'expected_cypher': expected_cypher,
            'expected_missing': row['expected_missing']
        }
        
        # Generate with LLM
        logger.info("  Generating with LLM...")
        llm_start = time.time()
        llm_result = llm_generator.generate(question)
        llm_time = time.time() - llm_start
        
        result['llm_cypher'] = llm_result['cypher']
        result['llm_status'] = llm_result['status']
        result['llm_time'] = llm_time
        result['llm_guardrail_violations'] = llm_result.get('guardrail_violations', [])
        
        # Generate with rule-based
        logger.info("  Generating with rule-based...")
        rb_start = time.time()
        rb_result = rulebased_generator.generate(question)
        rb_time = time.time() - rb_start
        
        result['rulebased_cypher'] = rb_result['cypher']
        result['rulebased_status'] = rb_result['status']
        result['rulebased_time'] = rb_time
        result['rulebased_guardrail_violations'] = rb_result.get('guardrail_violations', [])
        result['rulebased_debug_info'] = rb_result.get('debug_info', {})
        
        # Compare with expected (if available)
        if expected_cypher:
            logger.info("  Comparing with expected...")
            
            # LLM vs expected
            llm_comparison = compare_cypher_queries(expected_cypher, llm_result['cypher'], matcher)
            result['llm_exact_match'] = llm_comparison['exact_match']
            result['llm_normalized_match'] = llm_comparison['normalized_match']
            result['llm_similarity'] = llm_comparison['similarity']
            
            # Rule-based vs expected
            rb_comparison = compare_cypher_queries(expected_cypher, rb_result['cypher'], matcher)
            result['rulebased_exact_match'] = rb_comparison['exact_match']
            result['rulebased_normalized_match'] = rb_comparison['normalized_match']
            result['rulebased_similarity'] = rb_comparison['similarity']
            
            # Winner
            if rb_comparison['similarity'] > llm_comparison['similarity']:
                result['winner'] = 'rulebased'
            elif llm_comparison['similarity'] > rb_comparison['similarity']:
                result['winner'] = 'llm'
            else:
                result['winner'] = 'tie'
        else:
            result['llm_exact_match'] = None
            result['llm_normalized_match'] = None
            result['llm_similarity'] = None
            result['rulebased_exact_match'] = None
            result['rulebased_normalized_match'] = None
            result['rulebased_similarity'] = None
            result['winner'] = None
        
        # Compare LLM vs rule-based
        if llm_result['cypher'] and rb_result['cypher']:
            llm_rb_comparison = compare_cypher_queries(llm_result['cypher'], rb_result['cypher'], matcher)
            result['llm_rb_match'] = llm_rb_comparison['exact_match']
            result['llm_rb_similarity'] = llm_rb_comparison['similarity']
        else:
            result['llm_rb_match'] = None
            result['llm_rb_similarity'] = None
        
        results.append(result)
        
        logger.info(f"  LLM: {llm_result['cypher'][:60]}...")
        logger.info(f"  Rule-based: {rb_result['cypher'][:60]}...")
        if expected_cypher:
            logger.info(f"  Winner: {result['winner']}")
    
    # Close executor
    neo4j_executor.close()
    
    # Create results DataFrame
    results_df = pd.DataFrame(results)
    
    # Calculate summary statistics
    summary = calculate_summary_stats(results_df)
    
    # Save results
    save_results(results_df, summary, output_dir)
    
    return {
        'results': results_df,
        'summary': summary
    }


def calculate_summary_stats(results_df: pd.DataFrame) -> Dict[str, Any]:
    """Calculate summary statistics from results."""
    summary = {}
    
    # Filter rows with expected Cypher
    with_expected = results_df[results_df['expected_cypher'].notna()]
    
    if len(with_expected) > 0:
        # LLM metrics
        summary['llm_exact_match_rate'] = with_expected['llm_exact_match'].mean() * 100
        summary['llm_normalized_match_rate'] = with_expected['llm_normalized_match'].mean() * 100
        summary['llm_avg_similarity'] = with_expected['llm_similarity'].mean() * 100
        summary['llm_avg_time'] = results_df['llm_time'].mean()
        
        # Rule-based metrics
        summary['rulebased_exact_match_rate'] = with_expected['rulebased_exact_match'].mean() * 100
        summary['rulebased_normalized_match_rate'] = with_expected['rulebased_normalized_match'].mean() * 100
        summary['rulebased_avg_similarity'] = with_expected['rulebased_similarity'].mean() * 100
        summary['rulebased_avg_time'] = results_df['rulebased_time'].mean()
        
        # Winner counts
        summary['rulebased_wins'] = (with_expected['winner'] == 'rulebased').sum()
        summary['llm_wins'] = (with_expected['winner'] == 'llm').sum()
        summary['ties'] = (with_expected['winner'] == 'tie').sum()
        
        # Agreement between LLM and rule-based
        summary['llm_rb_agreement_rate'] = results_df['llm_rb_match'].mean() * 100 if results_df['llm_rb_match'].notna().any() else 0
        summary['llm_rb_avg_similarity'] = results_df['llm_rb_similarity'].mean() * 100 if results_df['llm_rb_similarity'].notna().any() else 0
    
    summary['total_rows'] = len(results_df)
    summary['rows_with_expected'] = len(with_expected)
    
    return summary


def save_results(results_df: pd.DataFrame, summary: Dict[str, Any], output_dir: str):
    """Save comparison results."""
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Save full results CSV
    csv_path = Path(output_dir) / 'comparison_results.csv'
    results_df.to_csv(csv_path, index=False)
    logger.info(f"Results saved to {csv_path}")
    
    # Save summary JSON
    summary_path = Path(output_dir) / 'comparison_summary.json'
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    logger.info(f"Summary saved to {summary_path}")
    
    # Generate markdown report
    report_path = Path(output_dir) / 'comparison_report.md'
    generate_report(results_df, summary, report_path)
    logger.info(f"Report saved to {report_path}")


def generate_report(results_df: pd.DataFrame, summary: Dict[str, Any], output_path: Path):
    """Generate markdown comparison report."""
    with open(output_path, 'w') as f:
        f.write("# Cypher Generator Comparison Report\n\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        f.write("## Summary Statistics\n\n")
        f.write(f"- **Total rows processed**: {summary['total_rows']}\n")
        f.write(f"- **Rows with expected Cypher**: {summary['rows_with_expected']}\n\n")
        
        if summary['rows_with_expected'] > 0:
            f.write("### LLM Generator Performance\n\n")
            f.write(f"- **Exact match rate**: {summary['llm_exact_match_rate']:.2f}%\n")
            f.write(f"- **Normalized match rate**: {summary['llm_normalized_match_rate']:.2f}%\n")
            f.write(f"- **Average similarity**: {summary['llm_avg_similarity']:.2f}%\n")
            f.write(f"- **Average time**: {summary['llm_avg_time']:.3f}s\n\n")
            
            f.write("### Rule-Based Generator Performance\n\n")
            f.write(f"- **Exact match rate**: {summary['rulebased_exact_match_rate']:.2f}%\n")
            f.write(f"- **Normalized match rate**: {summary['rulebased_normalized_match_rate']:.2f}%\n")
            f.write(f"- **Average similarity**: {summary['rulebased_avg_similarity']:.2f}%\n")
            f.write(f"- **Average time**: {summary['rulebased_avg_time']:.3f}s\n\n")
            
            f.write("### Head-to-Head Comparison\n\n")
            f.write(f"- **Rule-based wins**: {summary['rulebased_wins']} ({summary['rulebased_wins']/summary['rows_with_expected']*100:.1f}%)\n")
            f.write(f"- **LLM wins**: {summary['llm_wins']} ({summary['llm_wins']/summary['rows_with_expected']*100:.1f}%)\n")
            f.write(f"- **Ties**: {summary['ties']} ({summary['ties']/summary['rows_with_expected']*100:.1f}%)\n\n")
            
            f.write("### Agreement Between Generators\n\n")
            f.write(f"- **Exact agreement rate**: {summary['llm_rb_agreement_rate']:.2f}%\n")
            f.write(f"- **Average similarity**: {summary['llm_rb_avg_similarity']:.2f}%\n\n")
            
            # Top perfect matches
            f.write("## Top 10 Perfect Matches (Rule-Based)\n\n")
            perfect = results_df[results_df['rulebased_exact_match'] == True].head(10)
            for _, row in perfect.iterrows():
                f.write(f"### {row['question']}\n\n")
                f.write(f"**Expected**: `{row['expected_cypher']}`\n\n")
                f.write(f"**Generated**: `{row['rulebased_cypher']}`\n\n")
                f.write("---\n\n")
            
            # Top failures
            f.write("## Top 10 Rule-Based Failures (Lowest Similarity)\n\n")
            failures = results_df[results_df['expected_cypher'].notna()].nsmallest(10, 'rulebased_similarity')
            for _, row in failures.iterrows():
                f.write(f"### {row['question']}\n\n")
                f.write(f"**Expected**: `{row['expected_cypher']}`\n\n")
                f.write(f"**Generated**: `{row['rulebased_cypher']}`\n\n")
                f.write(f"**Similarity**: {row['rulebased_similarity']:.2f}%\n\n")
                f.write(f"**Debug Info**: {row['rulebased_debug_info']}\n\n")
                f.write("---\n\n")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='Compare LLM-based and rule-based Cypher generators',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument(
        '--input',
        type=str,
        required=True,
        help='Path to input CSV file'
    )
    
    parser.add_argument(
        '--config',
        type=str,
        default='configs/default.yaml',
        help='Path to configuration file (default: configs/default.yaml)'
    )
    
    parser.add_argument(
        '--outdir',
        type=str,
        required=True,
        help='Output directory for comparison results'
    )
    
    parser.add_argument(
        '--max-rows',
        type=int,
        default=None,
        help='Maximum number of rows to process (default: all)'
    )
    
    parser.add_argument(
        '--log-level',
        type=str,
        default='INFO',
        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
        help='Logging level (default: INFO)'
    )
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logging(args.log_level)
    
    logger.info("="*80)
    logger.info("Cypher Generator Comparison")
    logger.info("="*80)
    logger.info(f"Input CSV: {args.input}")
    logger.info(f"Config: {args.config}")
    logger.info(f"Output directory: {args.outdir}")
    logger.info(f"Max rows: {args.max_rows or 'all'}")
    logger.info("="*80)
    
    # Run comparison
    try:
        results = run_comparison(
            csv_path=args.input,
            config_path=args.config,
            output_dir=args.outdir,
            max_rows=args.max_rows
        )
        
        logger.info("\n" + "="*80)
        logger.info("Comparison completed successfully!")
        logger.info(f"Results available in: {args.outdir}")
        logger.info("="*80)
        
        # Print summary
        summary = results['summary']
        if summary['rows_with_expected'] > 0:
            logger.info("\nQuick Summary:")
            logger.info(f"  Rule-based exact match rate: {summary['rulebased_exact_match_rate']:.2f}%")
            logger.info(f"  LLM exact match rate: {summary['llm_exact_match_rate']:.2f}%")
            logger.info(f"  Rule-based wins: {summary['rulebased_wins']}")
            logger.info(f"  LLM wins: {summary['llm_wins']}")
        
    except Exception as e:
        logger.error(f"Comparison failed: {e}")
        import traceback
        logger.error(traceback.format_exc())
        sys.exit(1)


if __name__ == '__main__':
    main()
