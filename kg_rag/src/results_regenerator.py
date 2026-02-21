"""Results regenerator module for rebuilding answers from existing results."""
import json
import logging
import pandas as pd
from pathlib import Path
from typing import Dict, Any, List, Optional
import traceback

from .json_utils import to_jsonable, safe_json_dumps
from .result_parser import ResultParser
from .answer_generator import AnswerGenerator
from .evaluator import Evaluator
from .llm_client import LLMClient

logger = logging.getLogger(__name__)


class ResultsRegenerator:
    """Regenerate answers and evaluations from existing results CSV.
    
    This module:
    1. Loads existing results_full.csv
    2. Rebuilds rich snippets from normalized_json
    3. Regenerates answers (gold and generated) using new snippets
    4. Reruns all evaluations
    5. Writes updated results to new CSV
    """
    
    def __init__(self, config: Dict[str, Any]):
        """Initialize regenerator with configuration.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.pipeline_config = config.get('pipeline', {})
        
        # Paths
        self.input_csv_path = self.pipeline_config.get('input_results_csv_path')
        self.output_csv_path = self.pipeline_config.get('output_results_csv_path')
        self.overwrite = self.pipeline_config.get('overwrite', False)
        self.rerun_evaluations = self.pipeline_config.get('rerun_evaluations', True)
        self.regenerate_cypher = self.pipeline_config.get('regenerate_cypher', False)
        
        # Snippet config
        snippet_config = config.get('snippet_generation', {})
        self.max_properties = snippet_config.get('max_properties_per_node', 8)
        self.max_string_length = snippet_config.get('max_string_length', 300)
        self.max_list_items = snippet_config.get('max_list_items', 5)
        self.include_null_properties = snippet_config.get('include_null_properties', True)
        
        # Initialize components
        self.client = LLMClient()
        self.result_parser = ResultParser(
            max_snippet_length=config.get('result_parsing', {}).get('max_snippet_length', 500),
            max_properties_per_node=self.max_properties,
            max_string_length=self.max_string_length,
            max_list_items=self.max_list_items,
            include_null_properties=self.include_null_properties
        )
        self.answer_generator = AnswerGenerator(
            client=self.client,
            model=config.get('llm_model', 'gpt-4'),
            prompt_template=config.get('prompts', {}).get('answer_generation'),
            temperature=0.0
        )
        
        if self.rerun_evaluations:
            self.evaluator = Evaluator(
                client=self.client,
                model=config.get('llm_model', 'gpt-4'),
                judge_prompt_template=config.get('prompts', {}).get('judge'),
                attribution_prompt_template=config.get('prompts', {}).get('attribution'),
                temperature=0.0
            )
        else:
            self.evaluator = None
        
        logger.info(f"ResultsRegenerator initialized")
        logger.info(f"  Input: {self.input_csv_path}")
        logger.info(f"  Output: {self.output_csv_path}")
        logger.info(f"  Rerun evaluations: {self.rerun_evaluations}")
    
    def load_results(self, csv_path: str) -> pd.DataFrame:
        """Load existing results CSV.
        
        Args:
            csv_path: Path to results CSV
        
        Returns:
            DataFrame with results
        """
        logger.info(f"Loading results from {csv_path}")
        df = pd.read_csv(csv_path)
        logger.info(f"Loaded {len(df)} rows")
        return df
    
    def rebuild_snippets(self, normalized_json_str: str) -> List[Dict[str, Any]]:
        """Rebuild rich snippets from normalized JSON string.
        
        Args:
            normalized_json_str: JSON string of normalized records
        
        Returns:
            List of snippet dictionaries with rich content
        """
        if pd.isna(normalized_json_str) or not normalized_json_str:
            return []
        
        try:
            normalized_records = json.loads(normalized_json_str)
            if not normalized_records:
                return []
            
            # Use the result parser's snippet generation with rich content
            snippets = self.result_parser.generate_rich_snippets(normalized_records)
            return snippets
            
        except json.JSONDecodeError as e:
            logger.warning(f"Failed to parse normalized JSON: {e}")
            return []
        except Exception as e:
            logger.warning(f"Error rebuilding snippets: {e}")
            return []
    
    def regenerate_answers(self, row: pd.Series, 
                          expected_snippets: List[Dict], 
                          generated_snippets: List[Dict]) -> Dict[str, Any]:
        """Regenerate both gold and generated answers.
        
        Args:
            row: DataFrame row
            expected_snippets: Rebuilt expected snippets
            generated_snippets: Rebuilt generated snippets
        
        Returns:
            Dictionary with regenerated answers
        """
        question = row['question']
        result = {}
        
        # Determine execution status from original data
        expected_status = row.get('expected_exec_status', 'SKIPPED')
        generated_status = row.get('generated_exec_status', 'ERROR')
        
        # Regenerate gold answer
        if expected_snippets and expected_status not in ['ERROR', 'SKIPPED']:
            try:
                gold_answer = self.answer_generator.generate_answer(
                    question,
                    expected_snippets,
                    expected_status if expected_status else 'OK'
                )
                result['gold_answer'] = gold_answer
            except Exception as e:
                logger.warning(f"Error regenerating gold answer: {e}")
                result['gold_answer'] = {
                    'answer': f'[ABSTAIN: Error regenerating - {str(e)}]',
                    'abstention': {'is_abstained': True, 'reason': 'REGENERATION_ERROR'}
                }
        else:
            result['gold_answer'] = {
                'answer': '[No gold answer available]',
                'abstention': {'is_abstained': True, 'reason': 'NO_EXPECTED_DATA'}
            }
        
        # Regenerate generated answer
        if generated_snippets:
            try:
                gen_answer = self.answer_generator.generate_answer(
                    question,
                    generated_snippets,
                    generated_status if generated_status else 'OK'
                )
                result['generated_answer'] = gen_answer
            except Exception as e:
                logger.warning(f"Error regenerating generated answer: {e}")
                result['generated_answer'] = {
                    'answer': f'[ABSTAIN: Error regenerating - {str(e)}]',
                    'abstention': {'is_abstained': True, 'reason': 'REGENERATION_ERROR'}
                }
        else:
            result['generated_answer'] = {
                'answer': '[ABSTAIN: No generated data]',
                'abstention': {'is_abstained': True, 'reason': 'NO_GENERATED_DATA'}
            }
        
        return result
    
    def rerun_evaluations_for_row(self, row: pd.Series, 
                                  gold_answer: Dict, 
                                  generated_answer: Dict,
                                  expected_snippets: List[Dict],
                                  generated_snippets: List[Dict]) -> Dict[str, Any]:
        """Rerun all evaluations for a row.
        
        Args:
            row: DataFrame row
            gold_answer: Regenerated gold answer
            generated_answer: Regenerated generated answer
            expected_snippets: Expected snippets
            generated_snippets: Generated snippets
        
        Returns:
            Evaluation results dictionary
        """
        if not self.evaluator:
            return {}
        
        try:
            evaluation = self.evaluator.evaluate(
                row['question'],
                gold_answer,
                generated_answer,
                expected_snippets,
                generated_snippets
            )
            return evaluation
        except Exception as e:
            logger.warning(f"Error rerunning evaluation: {e}")
            return {'error': str(e)}
    
    def process_row(self, row: pd.Series, idx: int) -> Dict[str, Any]:
        """Process a single row for regeneration.
        
        Args:
            row: DataFrame row
            idx: Row index
        
        Returns:
            Updated row data as dictionary
        """
        logger.debug(f"Processing row {idx}: {row.get('row_id', 'unknown')}")
        
        result = row.to_dict()
        
        try:
            # Rebuild snippets from normalized JSON
            expected_snippets = self.rebuild_snippets(row.get('expected_normalized_json'))
            generated_snippets = self.rebuild_snippets(row.get('generated_normalized_json'))
            
            # Update snippets in result
            result['expected_snippets'] = safe_json_dumps(expected_snippets)
            result['generated_snippets'] = safe_json_dumps(generated_snippets)
            
            # Regenerate answers
            answers = self.regenerate_answers(row, expected_snippets, generated_snippets)
            
            result['gold_answer'] = answers['gold_answer'].get('answer', '')
            result['generated_answer'] = answers['generated_answer'].get('answer', '')
            result['gold_answer_json'] = safe_json_dumps(answers['gold_answer'])
            result['generated_answer_json'] = safe_json_dumps(answers['generated_answer'])
            
            # Rerun evaluations if enabled
            if self.rerun_evaluations and self.evaluator:
                evaluation = self.rerun_evaluations_for_row(
                    row, 
                    answers['gold_answer'], 
                    answers['generated_answer'],
                    expected_snippets,
                    generated_snippets
                )
                
                # Update evaluation metrics
                result['judge_correctness'] = evaluation.get('llm_judge', {}).get('correctness')
                result['judge_faithfulness'] = evaluation.get('llm_judge', {}).get('faithfulness')
                result['judge_relevance'] = evaluation.get('llm_judge', {}).get('relevance')
                result['judge_context_precision'] = evaluation.get('llm_judge', {}).get('context_precision')
                result['judge_error_tags'] = safe_json_dumps(evaluation.get('llm_judge', {}).get('error_tags', []))
                
                result['num_claims'] = evaluation.get('attribution_quality', {}).get('num_claims')
                result['num_cited_claims'] = evaluation.get('attribution_quality', {}).get('num_cited_claims')
                result['citation_precision'] = evaluation.get('attribution_quality', {}).get('citation_precision')
                result['citation_coverage'] = evaluation.get('attribution_quality', {}).get('citation_coverage')
                result['unsupported_claim_rate'] = evaluation.get('attribution_quality', {}).get('unsupported_claim_rate')
                
                result['bleu'] = evaluation.get('overlap_metrics', {}).get('bleu')
                result['rouge1_f1'] = evaluation.get('overlap_metrics', {}).get('rouge1_f1')
                result['rouge2_f1'] = evaluation.get('overlap_metrics', {}).get('rouge2_f1')
                result['rougeL_f1'] = evaluation.get('overlap_metrics', {}).get('rougeL_f1')
                
                result['bertscore_f1'] = evaluation.get('semantic_metrics', {}).get('bertscore_f1')
                result['sentence_similarity'] = evaluation.get('semantic_metrics', {}).get('sentence_similarity')
            
            result['has_error'] = False
            result['error_message'] = None
            
        except Exception as e:
            logger.error(f"Error processing row {idx}: {e}")
            logger.error(traceback.format_exc())
            result['has_error'] = True
            result['error_message'] = str(e)
        
        return result
    
    def save_results(self, results: List[Dict], output_path: str):
        """Save regenerated results to CSV.
        
        Args:
            results: List of row dictionaries
            output_path: Output CSV path
        """
        # Convert to JSON-safe before creating DataFrame
        safe_results = [to_jsonable(r) for r in results]
        df = pd.DataFrame(safe_results)
        
        # Ensure output directory exists
        output_dir = Path(output_path).parent
        output_dir.mkdir(parents=True, exist_ok=True)
        
        df.to_csv(output_path, index=False)
        logger.info(f"Results saved to {output_path}")
    
    def run(self):
        """Run the regeneration process."""
        logger.info("Starting results regeneration...")
        
        # Check output file
        if not self.overwrite and Path(self.output_csv_path).exists():
            logger.error(f"Output file already exists: {self.output_csv_path}")
            logger.error("Set 'overwrite: true' in config to overwrite")
            return
        
        # Load existing results
        df = self.load_results(self.input_csv_path)
        
        # Process each row
        results = []
        total_rows = len(df)
        
        for idx in range(total_rows):
            row = df.iloc[idx]
            
            if (idx + 1) % 10 == 0 or idx == 0:
                logger.info(f"Processing row {idx+1}/{total_rows}")
            
            result = self.process_row(row, idx)
            results.append(result)
        
        # Save results
        self.save_results(results, self.output_csv_path)
        
        # Print summary
        error_count = sum(1 for r in results if r.get('has_error'))
        abstain_count = sum(1 for r in results if 'ABSTAIN' in str(r.get('generated_answer', '')))
        
        logger.info(f"\nRegeneration complete!")
        logger.info(f"  Total rows: {total_rows}")
        logger.info(f"  Errors: {error_count}")
        logger.info(f"  Abstentions: {abstain_count} ({abstain_count/total_rows*100:.1f}%)")
        logger.info(f"  Output: {self.output_csv_path}")
