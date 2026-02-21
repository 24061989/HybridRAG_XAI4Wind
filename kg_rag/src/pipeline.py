"""Main pipeline orchestration module."""
import logging
import time
import traceback
from typing import Dict, Any, List
from pathlib import Path

from .llm_client import LLMClient
from .data_loader import DataLoader
from .neo4j_executor import Neo4jExecutor
from .cypher_generator import CypherGenerator
from .cypher_generator_rulebased import CypherGeneratorRuleBased
from .cypher_matcher import CypherMatcher
from .result_parser import ResultParser
from .answer_generator import AnswerGenerator
from .evaluator import Evaluator
from .output_writer import OutputWriter
from .checkpoint_manager import CheckpointManager
from .results_regenerator import ResultsRegenerator

logger = logging.getLogger(__name__)


class NL2CypherPipeline:
    """Main NL2Cypher evaluation pipeline."""
    
    def __init__(self, config: Dict[str, Any]):
        """Initialize pipeline with configuration.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        
        # Check run mode
        self.run_mode = config.get('pipeline', {}).get('run_mode', 'full_pipeline')
        logger.info(f"Pipeline run mode: {self.run_mode}")
        
        # For from_results_csv mode, use the regenerator instead
        if self.run_mode == 'from_results_csv':
            logger.info("Initializing in from_results_csv mode - will use ResultsRegenerator")
            self.regenerator = ResultsRegenerator(config)
            self.client = None
            self.neo4j_executor = None
            return
        
        # Initialize OpenAI LLM client for full_pipeline mode
        self.client = LLMClient()
        logger.info("OpenAI LLM client initialized")
        
        # Initialize components
        self._init_components()
    
    def _init_components(self):
        """Initialize all pipeline components."""
        logger.info("Initializing pipeline components...")
        
        # Neo4j executor
        self.neo4j_executor = Neo4jExecutor(
            uri=self.config['neo4j']['uri'],
            username=self.config['neo4j']['username'],
            password=self.config['neo4j']['password'],
            database=self.config['neo4j'].get('database', 'neo4j')
        )
        
        # Fetch schema
        logger.info("Fetching Neo4j schema...")
        self.schema = self.neo4j_executor.fetch_schema()
        logger.info(f"Schema fetched: {len(self.schema.get('node_labels', []))} node labels, "
                   f"{len(self.schema.get('relationship_types', []))} relationship types")
        
        # Cypher generator - choose between LLM and rule-based
        cypher_gen_config = self.config.get('cypher_generation', {})
        generation_method = cypher_gen_config.get('method', 'llm').lower()
        
        logger.info(f"Using {generation_method.upper()} Cypher generation method")
        
        if generation_method == 'rulebased':
            # Rule-based generator
            rulebased_config = cypher_gen_config.get('rulebased', {})
            kg_json_path = rulebased_config.get('kg_json_path')
            
            if not kg_json_path:
                raise ValueError("kg_json_path must be specified in config for rule-based generation")
            
            self.cypher_generator = CypherGeneratorRuleBased(
                kg_json_path=kg_json_path,
                similarity_threshold=rulebased_config.get('similarity_threshold', 0.70),
                default_limit=cypher_gen_config.get('default_limit', 50),
                enforce_limit=cypher_gen_config.get('enforce_limit', True)
            )
        else:
            # LLM-based generator
            self.cypher_generator = CypherGenerator(
                client=self.client,
                model=self.config.get('llm_model', 'gpt-4'),
                prompt_template=self.config.get('prompts', {}).get('cypher_generation'),
                default_limit=cypher_gen_config.get('default_limit', 50),
                enforce_limit=cypher_gen_config.get('enforce_limit', True),
                temperature=0.0
            )
            self.cypher_generator.set_schema(self.schema)
        
        # Cypher matcher
        self.cypher_matcher = CypherMatcher()
        
        # Result parser
        self.result_parser = ResultParser(
            max_snippet_length=self.config.get('result_parsing', {}).get('max_snippet_length', 500)
        )
        
        # Answer generator
        self.answer_generator = AnswerGenerator(
            client=self.client,
            model=self.config.get('llm_model', 'gpt-4'),
            prompt_template=self.config.get('prompts', {}).get('answer_generation'),
            temperature=0.0
        )
        
        # Evaluator
        self.evaluator = Evaluator(
            client=self.client,
            model=self.config.get('llm_model', 'gpt-4'),
            judge_prompt_template=self.config.get('prompts', {}).get('judge'),
            attribution_prompt_template=self.config.get('prompts', {}).get('attribution'),
            temperature=0.0
        )
        
        # Output writer
        self.output_writer = OutputWriter(
            output_dir=self.config['output_dir']
        )
        
        # Checkpoint manager
        self.checkpoint_manager = CheckpointManager(
            checkpoint_dir=str(Path(self.config['output_dir']) / 'checkpoints'),
            batch_size=self.config.get('checkpoint_batch_size', 5)
        )
        
        logger.info("All components initialized")
    
    def run(self, csv_path: str = None, resume: bool = False):
        """Run the pipeline based on configured run mode.
        
        Args:
            csv_path: Path to input CSV file (required for full_pipeline mode)
            resume: Whether to resume from checkpoint
        """
        # Handle different run modes
        if self.run_mode == 'from_results_csv':
            logger.info("Running in from_results_csv mode")
            self.regenerator.run()
            return
        
        if self.run_mode == 'regen_answers_only':
            logger.info("Running in regen_answers_only mode")
            # Similar to from_results_csv but skip evaluations
            regenerator = ResultsRegenerator(self.config)
            regenerator.rerun_evaluations = False
            regenerator.run()
            return
        
        # Full pipeline mode
        if not csv_path:
            raise ValueError("csv_path is required for full_pipeline mode")
        
        logger.info(f"Starting full pipeline on {csv_path}")
        start_time = time.time()
        
        # Load data
        loader = DataLoader(csv_path)
        df = loader.load()
        
        question_col = loader.get_question_col()
        code_col = loader.get_code_col()
        
        # Check for resume
        start_index = 0
        all_results = []
        
        if resume:
            checkpoint = self.checkpoint_manager.load_checkpoint()
            if checkpoint:
                start_index = checkpoint['last_row_index'] + 1
                all_results = self.checkpoint_manager.load_partial_results()
                # Safety truncation: ensure all_results is consistent with checkpoint
                all_results = all_results[:start_index]
                logger.info(f"Resuming from row {start_index} ({len(all_results)} partial results loaded)")
        
        # Process each row
        total_rows = len(df)
        
        for idx in range(start_index, total_rows):
            row = df.iloc[idx]
            trace_id = f"row_{idx}_{row['row_id']}"
            
            logger.info(f"\n{'='*80}")
            logger.info(f"Processing row {idx+1}/{total_rows} (trace_id: {trace_id})")
            logger.info(f"Question: {row[question_col][:100]}...")
            
            try:
                result = self._process_row(row, question_col, code_col, trace_id)
                result['trace_id'] = trace_id
                all_results.append(result)
                
                # Save result and checkpoint state after every row
                self.checkpoint_manager.save_result(result)
                self.checkpoint_manager.save_checkpoint(idx, total_rows)

                # Write interim results CSV + summary at batch intervals
                if self.checkpoint_manager.should_save(idx):
                    self.output_writer.write_interim_results(all_results, idx, total_rows)
                    logger.info(f"Interim results and summary saved at row {idx+1}/{total_rows}")

            except Exception as e:
                logger.error(f"Error processing row {idx}: {e}")
                logger.error(traceback.format_exc())

                # Save error result
                error_result = {
                    'row_id': row['row_id'],
                    'question': row[question_col],
                    'has_error': True,
                    'error_message': str(e),
                    'error_traceback': traceback.format_exc()
                }
                all_results.append(error_result)
                self.checkpoint_manager.save_result(error_result)
                self.checkpoint_manager.save_checkpoint(idx, total_rows)

                # Write interim results so partial progress is visible even on errors
                if self.checkpoint_manager.should_save(idx):
                    self.output_writer.write_interim_results(all_results, idx, total_rows)
        
        # Write outputs
        logger.info("\nGenerating output artifacts...")
        self.output_writer.write_results(all_results)
        
        # Clear checkpoint
        self.checkpoint_manager.clear_checkpoint()
        
        elapsed_time = time.time() - start_time
        logger.info(f"\nPipeline completed in {elapsed_time:.2f} seconds")
        logger.info(f"Results written to {self.config['output_dir']}")
    
    def _process_row(self, 
                    row, 
                    question_col: str, 
                    code_col: str,
                    trace_id: str) -> Dict[str, Any]:
        """Process a single row.
        
        Args:
            row: DataFrame row
            question_col: Name of question column
            code_col: Name of code column
            trace_id: Trace ID for logging
        
        Returns:
            Result dictionary
        """
        result = {
            'row_id': row['row_id'],
            'question': row[question_col],
            'expected_cypher': row[code_col] if code_col and not row['expected_missing'] else None,
            'expected_missing': row['expected_missing'],
            'has_error': False,
            'error_message': None
        }
        
        # 1. Generate Cypher
        logger.debug(f"[{trace_id}] Generating Cypher...")
        gen_result = self.cypher_generator.generate(row[question_col])
        result['generated_cypher'] = gen_result['cypher']
        result['cypher_generation_status'] = gen_result['status']
        result['cypher_guardrail_violations'] = gen_result['guardrail_violations']
        
        if gen_result['status'] == 'ERROR':
            logger.warning(f"[{trace_id}] Cypher generation failed: {gen_result['error_message']}")
        
        # 2. Compare Cypher (if expected is available)
        if not row['expected_missing'] and result['expected_cypher']:
            logger.debug(f"[{trace_id}] Comparing Cypher...")
            result['cypher_comparison'] = self.cypher_matcher.compare(
                result['expected_cypher'],
                result['generated_cypher']
            )
        else:
            result['cypher_comparison'] = {}
        
        # 3. Execute expected Cypher
        if not row['expected_missing'] and result['expected_cypher']:
            logger.debug(f"[{trace_id}] Executing expected Cypher...")
            result['expected_execution'] = self.neo4j_executor.execute_cypher(
                result['expected_cypher'],
                timeout=self.config.get('neo4j', {}).get('timeout', 30)
            )
        else:
            result['expected_execution'] = {'status': 'SKIPPED'}
        
        # 4. Execute generated Cypher
        if result['generated_cypher']:
            logger.debug(f"[{trace_id}] Executing generated Cypher...")
            result['generated_execution'] = self.neo4j_executor.execute_cypher(
                result['generated_cypher'],
                timeout=self.config.get('neo4j', {}).get('timeout', 30)
            )
        else:
            result['generated_execution'] = {'status': 'ERROR', 'error_message': 'No Cypher generated'}
        
        # 5. Parse expected results
        if result['expected_execution']['status'] != 'SKIPPED':
            logger.debug(f"[{trace_id}] Parsing expected results...")
            result['expected_parsed'] = self.result_parser.parse_result(
                result['expected_execution']
            )
        else:
            result['expected_parsed'] = {}
        
        # 6. Parse generated results
        logger.debug(f"[{trace_id}] Parsing generated results...")
        result['generated_parsed'] = self.result_parser.parse_result(
            result['generated_execution']
        )
        
        # 7. Generate gold answer (from expected)
        if result.get('expected_parsed') and result['expected_parsed'].get('snippets'):
            logger.debug(f"[{trace_id}] Generating gold answer...")
            result['gold_answer'] = self.answer_generator.generate_answer(
                row[question_col],
                result['expected_parsed']['snippets'],
                result['expected_execution']['status']
            )
        else:
            result['gold_answer'] = {'answer': '[No gold answer available]', 'abstention': {'is_abstained': True}}
        
        # 8. Generate answer from generated
        logger.debug(f"[{trace_id}] Generating answer from generated results...")
        result['generated_answer'] = self.answer_generator.generate_answer(
            row[question_col],
            result['generated_parsed']['snippets'],
            result['generated_execution']['status']
        )
        
        # 9. Evaluate
        logger.debug(f"[{trace_id}] Evaluating answers...")
        result['evaluation'] = self.evaluator.evaluate(
            row[question_col],
            result.get('gold_answer', {}),
            result['generated_answer'],
            result.get('expected_parsed', {}).get('snippets', []),
            result['generated_parsed']['snippets']
        )
        
        return result
    
    def close(self):
        """Close connections and cleanup."""
        if hasattr(self, 'neo4j_executor') and self.neo4j_executor:
            self.neo4j_executor.close()
        logger.info("Pipeline closed")
