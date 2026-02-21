#!/usr/bin/env python3
"""Standalone evaluation script for rule-based Cypher generator.

This script evaluates the rule-based generator without requiring Neo4j or LLM access.
It compares generated Cypher queries against expected queries from the dataset.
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
from collections import defaultdict

import pandas as pd
import re

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.cypher_generator_rulebased import CypherGeneratorRuleBased
from src.data_loader import DataLoader

logger = logging.getLogger(__name__)


def setup_logging(log_level: str = "INFO"):
    """Setup logging configuration."""
    log_format = '%(asctime)s - %(levelname)s - %(message)s'
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format=log_format,
        handlers=[logging.StreamHandler(sys.stdout)]
    )


def normalize_cypher(cypher: str, remove_limit: bool = True) -> str:
    """Normalize Cypher query for comparison."""
    # Remove extra whitespace
    normalized = re.sub(r'\s+', ' ', cypher.strip())
    
    # Remove LIMIT clauses if requested
    if remove_limit:
        normalized = re.sub(r'\s*LIMIT\s+\d+\s*$', '', normalized, flags=re.IGNORECASE)
    
    return normalized.upper()


def calculate_similarity(str1: str, str2: str) -> float:
    """Calculate similarity score between two strings."""
    from difflib import SequenceMatcher
    return SequenceMatcher(None, str1, str2).ratio() * 100


def categorize_question(question: str) -> str:
    """Categorize question by type."""
    question_lower = question.lower()
    
    if 'important detail' in question_lower or 'some detail' in question_lower:
        return 'details'
    elif 'general' in question_lower and 'activit' in question_lower:
        return 'general_property'
    elif 'general' in question_lower and 'image' in question_lower:
        return 'general_image'
    elif 'visual inspection image' in question_lower:
        return 'visual_image'
    elif 'alarm' in question_lower and 'affect' in question_lower:
        return 'alarms_affecting'
    elif 'fault event' in question_lower and 'affect' in question_lower and 'different' not in question_lower:
        return 'fault_events_multihop'
    elif 'different fault event' in question_lower:
        return 'different_fault_events'
    elif 'different part' in question_lower:
        return 'parts_of'
    elif 'specific preventive action' in question_lower:
        return 'preventive_actions_multihop'
    elif 'specific predictive activit' in question_lower:
        return 'predictive_actions_multihop'
    elif 'specific corrective action' in question_lower and 'affecting' in question_lower:
        return 'corrective_for_fault_affecting'
    elif 'specific preventive action' in question_lower and 'composed of' in question_lower:
        return 'preventive_for_composed'
    else:
        return 'other'


def evaluate_rulebased(csv_path: str,
                       kg_json_path: str,
                       output_dir: str,
                       max_rows: int = None) -> Dict[str, Any]:
    """Evaluate rule-based generator on dataset.
    
    Args:
        csv_path: Path to input CSV file
        kg_json_path: Path to KG JSON file
        output_dir: Output directory for results
        max_rows: Maximum number of rows to process (None for all)
    
    Returns:
        Dictionary with evaluation results
    """
    # Initialize rule-based generator
    logger.info("Initializing rule-based generator...")
    generator = CypherGeneratorRuleBased(
        kg_json_path=kg_json_path,
        similarity_threshold=0.70,
        default_limit=50,
        enforce_limit=False  # Don't enforce limit for evaluation
    )
    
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
    logger.info("="*80)
    
    start_time = time.time()
    
    for idx in range(total_rows):
        row = df.iloc[idx]
        question = row[question_col]
        expected_cypher = row[code_col] if code_col and not row['expected_missing'] else None
        
        logger.info(f"\nRow {idx+1}/{total_rows}")
        logger.debug(f"Question: {question}")
        
        result = {
            'row_id': row['row_id'],
            'question': question,
            'expected_cypher': expected_cypher,
            'question_category': categorize_question(question)
        }
        
        # Generate with rule-based
        gen_start = time.time()
        gen_result = generator.generate(question)
        gen_time = time.time() - gen_start
        
        result['generated_cypher'] = gen_result['cypher']
        result['generation_status'] = gen_result['status']
        result['generation_time'] = gen_time
        result['debug_info'] = gen_result.get('debug_info', {})
        
        # Compare with expected (if available)
        if expected_cypher:
            expected_norm = normalize_cypher(expected_cypher)
            generated_norm = normalize_cypher(gen_result['cypher'])
            
            result['exact_match'] = (expected_norm == generated_norm)
            result['similarity'] = calculate_similarity(expected_norm, generated_norm)
            result['expected_normalized'] = expected_norm
            result['generated_normalized'] = generated_norm
            
            # Log result
            if result['exact_match']:
                logger.info(f"✓ EXACT MATCH")
            else:
                logger.info(f"✗ DIFFER (similarity: {result['similarity']:.1f}%)")
                logger.debug(f"  Expected:  {expected_norm[:80]}...")
                logger.debug(f"  Generated: {generated_norm[:80]}...")
        else:
            result['exact_match'] = None
            result['similarity'] = None
        
        results.append(result)
    
    total_time = time.time() - start_time
    
    # Create results DataFrame
    results_df = pd.DataFrame(results)
    
    # Calculate summary statistics
    summary = calculate_summary_stats(results_df, total_time)
    
    # Save results
    save_results(results_df, summary, output_dir)
    
    return {
        'results': results_df,
        'summary': summary
    }


def calculate_summary_stats(results_df: pd.DataFrame, total_time: float) -> Dict[str, Any]:
    """Calculate summary statistics from results."""
    summary = {}
    
    # Filter rows with expected Cypher
    with_expected = results_df[results_df['expected_cypher'].notna()]
    
    if len(with_expected) > 0:
        # Overall metrics
        summary['exact_match_rate'] = with_expected['exact_match'].mean() * 100
        summary['avg_similarity'] = with_expected['similarity'].mean()
        summary['median_similarity'] = with_expected['similarity'].median()
        summary['min_similarity'] = with_expected['similarity'].min()
        summary['max_similarity'] = with_expected['similarity'].max()
        
        # Performance
        summary['avg_generation_time'] = results_df['generation_time'].mean()
        summary['total_time'] = total_time
        summary['queries_per_second'] = len(results_df) / total_time if total_time > 0 else 0
        
        # Breakdown by category
        summary['by_category'] = {}
        for category in results_df['question_category'].unique():
            cat_df = with_expected[with_expected['question_category'] == category]
            if len(cat_df) > 0:
                summary['by_category'][category] = {
                    'count': len(cat_df),
                    'exact_match_rate': cat_df['exact_match'].mean() * 100,
                    'avg_similarity': cat_df['similarity'].mean()
                }
        
        # Perfect matches
        perfect = with_expected[with_expected['exact_match'] == True]
        summary['perfect_matches'] = len(perfect)
        summary['perfect_match_examples'] = perfect.head(20)[['question', 'generated_cypher']].to_dict('records')
        
        # Failures
        failures = with_expected[with_expected['exact_match'] == False].nsmallest(20, 'similarity')
        summary['failures'] = len(with_expected[with_expected['exact_match'] == False])
        summary['failure_examples'] = failures[['question', 'expected_cypher', 'generated_cypher', 'similarity', 'debug_info']].to_dict('records')
    
    summary['total_rows'] = len(results_df)
    summary['rows_with_expected'] = len(with_expected)
    
    return summary


def save_results(results_df: pd.DataFrame, summary: Dict[str, Any], output_dir: str):
    """Save evaluation results."""
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Save full results CSV
    csv_path = Path(output_dir) / 'rulebased_evaluation.csv'
    results_df.to_csv(csv_path, index=False)
    logger.info(f"Results saved to {csv_path}")
    
    # Save summary JSON
    summary_path = Path(output_dir) / 'evaluation_summary.json'
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2, default=str)
    logger.info(f"Summary saved to {summary_path}")
    
    # Generate markdown report
    report_path = Path(output_dir) / 'evaluation_report.md'
    generate_report(results_df, summary, report_path)
    logger.info(f"Report saved to {report_path}")


def generate_report(results_df: pd.DataFrame, summary: Dict[str, Any], output_path: Path):
    """Generate markdown evaluation report."""
    with open(output_path, 'w') as f:
        f.write("# Rule-Based Cypher Generator Evaluation Report\n\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        f.write("## Summary Statistics\n\n")
        f.write(f"- **Total queries processed**: {summary['total_rows']}\n")
        f.write(f"- **Queries with expected Cypher**: {summary['rows_with_expected']}\n")
        f.write(f"- **Total processing time**: {summary['total_time']:.2f}s\n")
        f.write(f"- **Queries per second**: {summary['queries_per_second']:.2f}\n")
        f.write(f"- **Average generation time**: {summary['avg_generation_time']*1000:.1f}ms\n\n")
        
        if summary['rows_with_expected'] > 0:
            f.write("## Accuracy Metrics\n\n")
            f.write(f"- **Exact match rate**: {summary['exact_match_rate']:.2f}%\n")
            f.write(f"- **Perfect matches**: {summary['perfect_matches']}/{summary['rows_with_expected']}\n")
            f.write(f"- **Failures**: {summary['failures']}/{summary['rows_with_expected']}\n\n")
            
            f.write("## Similarity Scores\n\n")
            f.write(f"- **Average**: {summary['avg_similarity']:.2f}%\n")
            f.write(f"- **Median**: {summary['median_similarity']:.2f}%\n")
            f.write(f"- **Min**: {summary['min_similarity']:.2f}%\n")
            f.write(f"- **Max**: {summary['max_similarity']:.2f}%\n\n")
            
            # Breakdown by category
            f.write("## Performance by Question Category\n\n")
            f.write("| Category | Count | Exact Match Rate | Avg Similarity |\n")
            f.write("|----------|-------|------------------|----------------|\n")
            for category, stats in sorted(summary['by_category'].items(), 
                                         key=lambda x: x[1]['exact_match_rate'], 
                                         reverse=True):
                f.write(f"| {category} | {stats['count']} | {stats['exact_match_rate']:.1f}% | {stats['avg_similarity']:.1f}% |\n")
            f.write("\n")
            
            # Top perfect matches
            f.write("## Top 10 Perfect Matches\n\n")
            for i, example in enumerate(summary['perfect_match_examples'][:10], 1):
                f.write(f"### {i}. {example['question']}\n\n")
                f.write(f"```cypher\n{example['generated_cypher']}\n```\n\n")
            
            # Top failures
            f.write("## Top 10 Failures (Lowest Similarity)\n\n")
            for i, example in enumerate(summary['failure_examples'][:10], 1):
                f.write(f"### {i}. {example['question']}\n\n")
                f.write(f"**Expected:**\n```cypher\n{example['expected_cypher']}\n```\n\n")
                f.write(f"**Generated:**\n```cypher\n{example['generated_cypher']}\n```\n\n")
                f.write(f"**Similarity**: {example['similarity']:.1f}%\n\n")
                f.write(f"**Debug Info**: \n```json\n{json.dumps(example['debug_info'], indent=2)}\n```\n\n")
                f.write("---\n\n")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='Evaluate rule-based Cypher generator',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument(
        '--input',
        type=str,
        required=True,
        help='Path to input CSV file'
    )
    
    parser.add_argument(
        '--kg-json',
        type=str,
        default='/home/ubuntu/Uploads/CompleteKG_XAI4Wind_v1.json',
        help='Path to KG JSON file (default: /home/ubuntu/Uploads/CompleteKG_XAI4Wind_v1.json)'
    )
    
    parser.add_argument(
        '--outdir',
        type=str,
        required=True,
        help='Output directory for evaluation results'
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
    logger.info("Rule-Based Cypher Generator Evaluation")
    logger.info("="*80)
    logger.info(f"Input CSV: {args.input}")
    logger.info(f"KG JSON: {args.kg_json}")
    logger.info(f"Output directory: {args.outdir}")
    logger.info(f"Max rows: {args.max_rows or 'all'}")
    logger.info("="*80)
    
    # Run evaluation
    try:
        results = evaluate_rulebased(
            csv_path=args.input,
            kg_json_path=args.kg_json,
            output_dir=args.outdir,
            max_rows=args.max_rows
        )
        
        logger.info("\n" + "="*80)
        logger.info("Evaluation completed successfully!")
        logger.info(f"Results available in: {args.outdir}")
        logger.info("="*80)
        
        # Print summary
        summary = results['summary']
        if summary['rows_with_expected'] > 0:
            logger.info("\n📊 Quick Summary:")
            logger.info(f"  ✓ Exact match rate: {summary['exact_match_rate']:.2f}%")
            logger.info(f"  📈 Average similarity: {summary['avg_similarity']:.2f}%")
            logger.info(f"  ⚡ Queries/second: {summary['queries_per_second']:.2f}")
            logger.info(f"  🎯 Perfect matches: {summary['perfect_matches']}/{summary['rows_with_expected']}")
        
    except Exception as e:
        logger.error(f"Evaluation failed: {e}")
        import traceback
        logger.error(traceback.format_exc())
        sys.exit(1)


if __name__ == '__main__':
    main()
