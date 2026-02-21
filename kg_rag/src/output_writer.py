"""Output generation module for results CSV, summary report, and error cases."""
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List
import pandas as pd
import numpy as np
from collections import Counter, defaultdict

from .json_utils import to_jsonable, safe_json_dump, safe_json_dumps

logger = logging.getLogger(__name__)


class OutputWriter:
    """Generate output artifacts from pipeline results."""
    
    def __init__(self, output_dir: str):
        """Initialize output writer.
        
        Args:
            output_dir: Directory for output files
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.error_cases_dir = self.output_dir / "error_cases"
        self.error_cases_dir.mkdir(parents=True, exist_ok=True)
    
    def write_results(self, results: List[Dict[str, Any]]):
        """Write all output artifacts.
        
        Args:
            results: List of row-level results
        """
        logger.info("Writing output artifacts...")
        
        # Write results CSV
        self._write_results_csv(results)
        
        # Write summary report
        self._write_summary_report(results)
        
        # Write error cases
        self._write_error_cases(results)
        
        logger.info(f"Output artifacts written to {self.output_dir}")
    
    def _write_results_csv(self, results: List[Dict[str, Any]]):
        """Write row-level results to CSV.

        Args:
            results: List of row-level results
        """
        rows = self._flatten_results(results)
        df = pd.DataFrame(rows)
        output_path = self.output_dir / "results_full.csv"
        df.to_csv(output_path, index=False)
        logger.info(f"Results CSV written to {output_path}")

    def _flatten_results(self, results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Flatten result dicts into flat rows suitable for CSV.

        Args:
            results: List of row-level results

        Returns:
            List of flattened row dicts
        """
        rows = []
        for result in results:
            row = {
                'row_id': result.get('row_id'),
                'question': result.get('question'),
                'expected_cypher': result.get('expected_cypher'),
                'generated_cypher': result.get('generated_cypher'),
                'cypher_exact_match': result.get('cypher_comparison', {}).get('exact_match'),
                'cypher_normalized_match': result.get('cypher_comparison', {}).get('normalized_match'),
                'cypher_similarity': result.get('cypher_comparison', {}).get('similarity_score'),
                'cypher_diff': result.get('cypher_comparison', {}).get('diff', ''),
                'expected_exec_status': result.get('expected_execution', {}).get('status'),
                'expected_runtime': result.get('expected_execution', {}).get('runtime'),
                'expected_record_count': result.get('expected_execution', {}).get('record_count'),
                'generated_exec_status': result.get('generated_execution', {}).get('status'),
                'generated_runtime': result.get('generated_execution', {}).get('runtime'),
                'generated_record_count': result.get('generated_execution', {}).get('record_count'),
                'expected_shape_signature': result.get('expected_parsed', {}).get('shape_signature'),
                'generated_shape_signature': result.get('generated_parsed', {}).get('shape_signature'),
                'expected_normalized_json': safe_json_dumps(result.get('expected_parsed', {}).get('normalized_json')),
                'generated_normalized_json': safe_json_dumps(result.get('generated_parsed', {}).get('normalized_json')),
                'expected_snippets': safe_json_dumps(result.get('expected_parsed', {}).get('snippets', [])),
                'generated_snippets': safe_json_dumps(result.get('generated_parsed', {}).get('snippets', [])),
                'gold_answer': result.get('gold_answer', {}).get('answer'),
                'generated_answer': result.get('generated_answer', {}).get('answer'),
                'gold_answer_json': safe_json_dumps(result.get('gold_answer')),
                'generated_answer_json': safe_json_dumps(result.get('generated_answer')),
                'judge_correctness': result.get('evaluation', {}).get('llm_judge', {}).get('correctness'),
                'judge_faithfulness': result.get('evaluation', {}).get('llm_judge', {}).get('faithfulness'),
                'judge_relevance': result.get('evaluation', {}).get('llm_judge', {}).get('relevance'),
                'judge_context_precision': result.get('evaluation', {}).get('llm_judge', {}).get('context_precision'),
                'judge_error_tags': safe_json_dumps(result.get('evaluation', {}).get('llm_judge', {}).get('error_tags', [])),
                'num_claims': result.get('evaluation', {}).get('attribution_quality', {}).get('num_claims'),
                'num_cited_claims': result.get('evaluation', {}).get('attribution_quality', {}).get('num_cited_claims'),
                'citation_precision': result.get('evaluation', {}).get('attribution_quality', {}).get('citation_precision'),
                'citation_coverage': result.get('evaluation', {}).get('attribution_quality', {}).get('citation_coverage'),
                'unsupported_claim_rate': result.get('evaluation', {}).get('attribution_quality', {}).get('unsupported_claim_rate'),
                'bleu': result.get('evaluation', {}).get('overlap_metrics', {}).get('bleu'),
                'rouge1_f1': result.get('evaluation', {}).get('overlap_metrics', {}).get('rouge1_f1'),
                'rouge2_f1': result.get('evaluation', {}).get('overlap_metrics', {}).get('rouge2_f1'),
                'rougeL_f1': result.get('evaluation', {}).get('overlap_metrics', {}).get('rougeL_f1'),
                'bertscore_f1': result.get('evaluation', {}).get('semantic_metrics', {}).get('bertscore_f1'),
                'sentence_similarity': result.get('evaluation', {}).get('semantic_metrics', {}).get('sentence_similarity'),
                'kg_paths_count': len(result.get('generated_answer', {}).get('used_sources_summary', {}).get('kg_artifacts', [])),
                'kg_nodes_count': len(result.get('generated_parsed', {}).get('metadata', {}).get('node_ids', [])),
                'has_error': result.get('has_error', False),
                'error_message': result.get('error_message', ''),
                'expected_missing': result.get('expected_missing', False)
            }
            rows.append(row)
        return rows

    def compute_summary_metrics(self, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Compute aggregate summary metrics from results.

        Args:
            results: List of row-level results

        Returns:
            Dict of aggregate metrics
        """
        total = len(results)
        if total == 0:
            return {'total_rows': 0}

        # Success rates
        gen_success = sum(1 for r in results if r.get('generated_execution', {}).get('status') == 'OK')
        gen_empty = sum(1 for r in results if r.get('generated_execution', {}).get('status') == 'EMPTY')
        gen_error = sum(1 for r in results if r.get('generated_execution', {}).get('status') == 'ERROR')

        # Cypher matching
        exact_matches = sum(1 for r in results if r.get('cypher_comparison', {}).get('exact_match'))
        norm_matches = sum(1 for r in results if r.get('cypher_comparison', {}).get('normalized_match'))
        similarities = [r.get('cypher_comparison', {}).get('similarity_score', 0) for r in results]
        avg_sim = float(np.mean(similarities)) if similarities else 0.0

        # Judge scores
        judge_metrics_names = ['correctness', 'faithfulness', 'relevance', 'context_precision']
        judge_scores = {}
        for metric in judge_metrics_names:
            scores = [r.get('evaluation', {}).get('llm_judge', {}).get(metric, 0) for r in results]
            scores = [s for s in scores if s is not None and s > 0]
            if scores:
                judge_scores[metric] = {
                    'mean': float(np.mean(scores)),
                    'median': float(np.median(scores)),
                    'std': float(np.std(scores)),
                    'min': float(np.min(scores)),
                    'max': float(np.max(scores)),
                }

        # Attribution
        citation_precisions = [r.get('evaluation', {}).get('attribution_quality', {}).get('citation_precision', 0) for r in results]
        citation_precisions = [c for c in citation_precisions if c is not None]
        citation_coverages = [r.get('evaluation', {}).get('attribution_quality', {}).get('citation_coverage', 0) for r in results]
        citation_coverages = [c for c in citation_coverages if c is not None]
        unsupported_rates = [r.get('evaluation', {}).get('attribution_quality', {}).get('unsupported_claim_rate', 0) for r in results]
        unsupported_rates = [u for u in unsupported_rates if u is not None]

        # Overlap metrics
        bleu_scores = [r.get('evaluation', {}).get('overlap_metrics', {}).get('bleu') for r in results]
        bleu_scores = [b for b in bleu_scores if b is not None]
        rouge1_scores = [r.get('evaluation', {}).get('overlap_metrics', {}).get('rouge1_f1') for r in results]
        rouge1_scores = [s for s in rouge1_scores if s is not None]
        rouge2_scores = [r.get('evaluation', {}).get('overlap_metrics', {}).get('rouge2_f1') for r in results]
        rouge2_scores = [s for s in rouge2_scores if s is not None]
        rougeL_scores = [r.get('evaluation', {}).get('overlap_metrics', {}).get('rougeL_f1') for r in results]
        rougeL_scores = [s for s in rougeL_scores if s is not None]

        # Semantic metrics
        bertscore_scores = [r.get('evaluation', {}).get('semantic_metrics', {}).get('bertscore_f1') for r in results]
        bertscore_scores = [b for b in bertscore_scores if b is not None]
        sent_sim_scores = [r.get('evaluation', {}).get('semantic_metrics', {}).get('sentence_similarity') for r in results]
        sent_sim_scores = [s for s in sent_sim_scores if s is not None]

        return {
            'total_rows': total,
            'success_rates': {'ok': gen_success, 'empty': gen_empty, 'error': gen_error},
            'cypher_matching': {
                'exact_match': exact_matches,
                'normalized_match': norm_matches,
                'avg_similarity': avg_sim,
            },
            'judge_scores': judge_scores,
            'attribution': {
                'mean_citation_precision': float(np.mean(citation_precisions)) if citation_precisions else None,
                'mean_citation_coverage': float(np.mean(citation_coverages)) if citation_coverages else None,
                'mean_unsupported_rate': float(np.mean(unsupported_rates)) if unsupported_rates else None,
            },
            'overlap_metrics': {
                'mean_bleu': float(np.mean(bleu_scores)) if bleu_scores else None,
                'mean_rouge1_f1': float(np.mean(rouge1_scores)) if rouge1_scores else None,
                'mean_rouge2_f1': float(np.mean(rouge2_scores)) if rouge2_scores else None,
                'mean_rougeL_f1': float(np.mean(rougeL_scores)) if rougeL_scores else None,
            },
            'semantic_metrics': {
                'mean_bertscore_f1': float(np.mean(bertscore_scores)) if bertscore_scores else None,
                'mean_sentence_similarity': float(np.mean(sent_sim_scores)) if sent_sim_scores else None,
            },
        }

    def write_interim_results(self, results: List[Dict[str, Any]], checkpoint_idx: int, total_rows: int = None):
        """Write interim results CSV and summary at a checkpoint interval.

        Args:
            results: List of row-level results processed so far
            checkpoint_idx: Current row index (0-based)
            total_rows: Total number of rows in the dataset (optional)
        """
        if not results:
            return

        # Write interim CSV (overwrites each time)
        rows = self._flatten_results(results)
        df = pd.DataFrame(rows)
        csv_path = self.output_dir / "results_checkpoint.csv"
        df.to_csv(csv_path, index=False)

        # Compute metrics and write interim summary
        metrics = self.compute_summary_metrics(results)
        total = metrics['total_rows']

        progress = f"{total}"
        if total_rows is not None:
            progress = f"{total}/{total_rows}"

        lines = []
        lines.append(f"# NL2Cypher Evaluation Pipeline - Interim Summary\n")
        lines.append(f"**Interim Summary — {progress} rows processed**\n")
        lines.append(f"**Timestamp:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

        # Success rates
        sr = metrics['success_rates']
        lines.append("## Success Rates\n")
        lines.append(f"- **Generated Cypher Execution:**")
        lines.append(f"  - Success (OK): {sr['ok']} ({sr['ok']/total*100:.1f}%)")
        lines.append(f"  - Empty: {sr['empty']} ({sr['empty']/total*100:.1f}%)")
        lines.append(f"  - Error: {sr['error']} ({sr['error']/total*100:.1f}%)")
        lines.append("")

        # Cypher matching
        cm = metrics['cypher_matching']
        lines.append("## Cypher Matching\n")
        lines.append(f"- **Exact Match:** {cm['exact_match']} ({cm['exact_match']/total*100:.1f}%)")
        lines.append(f"- **Normalized Match:** {cm['normalized_match']} ({cm['normalized_match']/total*100:.1f}%)")
        lines.append(f"- **Average Similarity:** {cm['avg_similarity']:.3f}")
        lines.append("")

        # Judge scores
        lines.append("## LLM Judge Scores\n")
        for metric, stats in metrics['judge_scores'].items():
            lines.append(f"**{metric.replace('_', ' ').title()}:**")
            lines.append(f"- Mean: {stats['mean']:.2f}")
            lines.append(f"- Median: {stats['median']:.2f}")
            lines.append(f"- Std: {stats['std']:.2f}")
            lines.append(f"- Min: {stats['min']:.2f}, Max: {stats['max']:.2f}")
            lines.append("")

        # Attribution
        att = metrics['attribution']
        lines.append("## Attribution Quality\n")
        if att['mean_citation_precision'] is not None:
            lines.append(f"- **Mean Citation Precision:** {att['mean_citation_precision']:.3f}")
        if att['mean_citation_coverage'] is not None:
            lines.append(f"- **Mean Citation Coverage:** {att['mean_citation_coverage']:.3f}")
        if att['mean_unsupported_rate'] is not None:
            lines.append(f"- **Mean Unsupported Claim Rate:** {att['mean_unsupported_rate']:.3f}")
        lines.append("")

        # Overlap metrics
        om = metrics['overlap_metrics']
        lines.append("## Overlap Metrics\n")
        if om['mean_bleu'] is not None:
            lines.append(f"- **Mean BLEU:** {om['mean_bleu']:.3f}")
        if om['mean_rouge1_f1'] is not None:
            lines.append(f"- **Mean ROUGE-1 F1:** {om['mean_rouge1_f1']:.3f}")
        if om['mean_rouge2_f1'] is not None:
            lines.append(f"- **Mean ROUGE-2 F1:** {om['mean_rouge2_f1']:.3f}")
        if om['mean_rougeL_f1'] is not None:
            lines.append(f"- **Mean ROUGE-L F1:** {om['mean_rougeL_f1']:.3f}")
        lines.append("")

        # Semantic metrics
        sm = metrics['semantic_metrics']
        lines.append("## Semantic Metrics\n")
        if sm['mean_bertscore_f1'] is not None:
            lines.append(f"- **Mean BERTScore F1:** {sm['mean_bertscore_f1']:.3f}")
        if sm['mean_sentence_similarity'] is not None:
            lines.append(f"- **Mean Sentence Similarity:** {sm['mean_sentence_similarity']:.3f}")
        lines.append("")

        summary_path = self.output_dir / "summary_checkpoint.md"
        with open(summary_path, 'w') as f:
            f.write('\n'.join(lines))

        logger.info(f"Interim results written: {csv_path}, {summary_path}")

    def _write_summary_report(self, results: List[Dict[str, Any]]):
        """Write summary report in Markdown.

        Args:
            results: List of row-level results
        """
        metrics = self.compute_summary_metrics(results)
        total = metrics['total_rows']

        report_lines = []
        report_lines.append("# NL2Cypher Evaluation Pipeline - Summary Report\n")
        report_lines.append(f"**Total Rows:** {total}\n")

        # Success rates
        sr = metrics['success_rates']
        report_lines.append("## Success Rates\n")
        report_lines.append(f"- **Generated Cypher Execution:**")
        report_lines.append(f"  - Success (OK): {sr['ok']} ({sr['ok']/total*100:.1f}%)")
        report_lines.append(f"  - Empty: {sr['empty']} ({sr['empty']/total*100:.1f}%)")
        report_lines.append(f"  - Error: {sr['error']} ({sr['error']/total*100:.1f}%)")
        report_lines.append("")

        # Cypher matching
        cm = metrics['cypher_matching']
        report_lines.append("## Cypher Matching\n")
        report_lines.append(f"- **Exact Match:** {cm['exact_match']} ({cm['exact_match']/total*100:.1f}%)")
        report_lines.append(f"- **Normalized Match:** {cm['normalized_match']} ({cm['normalized_match']/total*100:.1f}%)")
        report_lines.append(f"- **Average Similarity:** {cm['avg_similarity']:.3f}")
        report_lines.append("")

        # Judge scores
        report_lines.append("## LLM Judge Scores\n")
        for metric, stats in metrics['judge_scores'].items():
            report_lines.append(f"**{metric.replace('_', ' ').title()}:**")
            report_lines.append(f"- Mean: {stats['mean']:.2f}")
            report_lines.append(f"- Median: {stats['median']:.2f}")
            report_lines.append(f"- Std: {stats['std']:.2f}")
            report_lines.append(f"- Min: {stats['min']:.2f}, Max: {stats['max']:.2f}")
            report_lines.append("")

        # Attribution metrics
        att = metrics['attribution']
        report_lines.append("## Attribution Quality\n")
        if att['mean_citation_precision'] is not None:
            report_lines.append(f"- **Mean Citation Precision:** {att['mean_citation_precision']:.3f}")
        if att['mean_citation_coverage'] is not None:
            report_lines.append(f"- **Mean Citation Coverage:** {att['mean_citation_coverage']:.3f}")
        if att['mean_unsupported_rate'] is not None:
            report_lines.append(f"- **Mean Unsupported Claim Rate:** {att['mean_unsupported_rate']:.3f}")
        report_lines.append("")

        # Error tags (not in compute_summary_metrics — kept inline as it's report-specific)
        report_lines.append("## Top Error Tags\n")

        all_error_tags = []
        for r in results:
            tags = r.get('evaluation', {}).get('llm_judge', {}).get('error_tags', [])
            if tags:
                all_error_tags.extend(tags)

        if all_error_tags:
            tag_counts = Counter(all_error_tags)
            report_lines.append("| Error Tag | Count | Percentage |")
            report_lines.append("|-----------|-------|------------|")
            for tag, count in tag_counts.most_common(10):
                pct = count / total * 100
                report_lines.append(f"| {tag} | {count} | {pct:.1f}% |")
        else:
            report_lines.append("No error tags found.")
        report_lines.append("")

        # Correlations
        report_lines.append("## Correlation Analysis\n")
        report_lines.append("Analyzing correlation between Cypher similarity and answer quality...\n")

        data_for_corr = []
        for r in results:
            sim = r.get('cypher_comparison', {}).get('similarity_score')
            correctness = r.get('evaluation', {}).get('llm_judge', {}).get('correctness')
            if sim is not None and correctness is not None and correctness > 0:
                data_for_corr.append((sim, correctness))

        if len(data_for_corr) > 2:
            sims, corrs = zip(*data_for_corr)
            correlation = np.corrcoef(sims, corrs)[0, 1]
            report_lines.append(f"- **Cypher Similarity vs. Correctness:** {correlation:.3f}")
        report_lines.append("")

        # Worst cases
        report_lines.append("## Worst 20 Cases\n")
        report_lines.append("Cases with lowest correctness scores:\n")

        sorted_results = sorted(
            results,
            key=lambda r: r.get('evaluation', {}).get('llm_judge', {}).get('correctness', 0)
        )

        report_lines.append("| Row ID | Question | Correctness | Error Tags |")
        report_lines.append("|--------|----------|-------------|------------|")

        for r in sorted_results[:20]:
            row_id = r.get('row_id', 'N/A')[:12]
            question = r.get('question', '')[:50] + '...' if len(r.get('question', '')) > 50 else r.get('question', '')
            correctness = r.get('evaluation', {}).get('llm_judge', {}).get('correctness', 0)
            error_tags = ', '.join(r.get('evaluation', {}).get('llm_judge', {}).get('error_tags', [])[:3])
            report_lines.append(f"| {row_id} | {question} | {correctness} | {error_tags} |")

        report_lines.append("")

        # Write report
        report_path = self.output_dir / "summary_report.md"
        with open(report_path, 'w') as f:
            f.write('\n'.join(report_lines))

        logger.info(f"Summary report written to {report_path}")
    
    def _write_error_cases(self, results: List[Dict[str, Any]]):
        """Write detailed error case bundles.
        
        Args:
            results: List of row-level results
        """
        error_cases = [
            r for r in results 
            if r.get('has_error') or 
               r.get('generated_execution', {}).get('status') == 'ERROR' or
               r.get('evaluation', {}).get('llm_judge', {}).get('correctness', 5) < 3
        ]
        
        logger.info(f"Writing {len(error_cases)} error case bundles...")
        
        for result in error_cases[:100]:  # Limit to first 100 error cases
            row_id = result.get('row_id', 'unknown')
            error_file = self.error_cases_dir / f"{row_id}.json"
            
            with open(error_file, 'w') as f:
                safe_json_dump(result, f, indent=2)
        
        logger.info(f"Error cases written to {self.error_cases_dir}")
