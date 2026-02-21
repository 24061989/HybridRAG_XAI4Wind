#!/usr/bin/env python3
"""Entry point for NL2Cypher evaluation pipeline."""
import os
import sys
import argparse
import logging
import yaml
from pathlib import Path
from datetime import datetime

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.pipeline import NL2CypherPipeline


def setup_logging(log_file: str = None, log_level: str = "INFO"):
    """Setup logging configuration.
    
    Args:
        log_file: Path to log file (optional)
        log_level: Log level (DEBUG, INFO, WARNING, ERROR)
    """
    log_format = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    
    handlers = [logging.StreamHandler(sys.stdout)]
    
    if log_file:
        handlers.append(logging.FileHandler(log_file))
    
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format=log_format,
        handlers=handlers
    )


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file.
    
    Args:
        config_path: Path to config file
    
    Returns:
        Configuration dictionary
    """
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Override with environment variables
    if 'NEO4J_PASSWORD' in os.environ:
        config['neo4j']['password'] = os.environ['NEO4J_PASSWORD']
    
    if 'NEO4J_URI' in os.environ:
        config['neo4j']['uri'] = os.environ['NEO4J_URI']
    
    if 'NEO4J_USERNAME' in os.environ:
        config['neo4j']['username'] = os.environ['NEO4J_USERNAME']
    
    return config


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='NL2Cypher Evaluation Pipeline',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run on full CSV with default config
  python run_pipeline.py --input data.csv --outdir runs/run_001
  
  # Run with custom config
  python run_pipeline.py --input data.csv --outdir runs/run_002 --config configs/custom.yaml
  
  # Resume from checkpoint
  python run_pipeline.py --input data.csv --outdir runs/run_001 --resume
  
  # Run with debug logging
  python run_pipeline.py --input data.csv --outdir runs/run_001 --log-level DEBUG
        """
    )
    
    parser.add_argument(
        '--input',
        type=str,
        help='Path to input CSV file with questions and expected Cypher'
    )
    
    parser.add_argument(
        '--outdir',
        type=str,
        help='Output directory for results'
    )
    
    parser.add_argument(
        '--config',
        type=str,
        default='configs/default.yaml',
        help='Path to configuration YAML file (default: configs/default.yaml)'
    )
    
    parser.add_argument(
        '--resume',
        action='store_true',
        help='Resume from last checkpoint if available'
    )
    
    parser.add_argument(
        '--log-level',
        type=str,
        default='INFO',
        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
        help='Logging level (default: INFO)'
    )
    
    parser.add_argument(
        '--neo4j-uri',
        type=str,
        help='Neo4j URI (overrides config file)'
    )
    
    parser.add_argument(
        '--neo4j-password',
        type=str,
        help='Neo4j password (overrides config file and env var)'
    )
    
    args = parser.parse_args()
    
    # Validate input file
    if not os.path.exists(args.input):
        print(f"Error: Input file not found: {args.input}")
        sys.exit(1)
    
    # Validate config file
    if not os.path.exists(args.config):
        print(f"Error: Config file not found: {args.config}")
        sys.exit(1)
    
    # Create output directory
    Path(args.outdir).mkdir(parents=True, exist_ok=True)
    
    # Setup logging
    log_file = os.path.join(args.outdir, f'pipeline_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log')
    setup_logging(log_file=log_file, log_level=args.log_level)
    
    logger = logging.getLogger(__name__)
    logger.info("="*80)
    logger.info("NL2Cypher Evaluation Pipeline")
    logger.info("="*80)
    logger.info(f"Input CSV: {args.input}")
    logger.info(f"Output directory: {args.outdir}")
    logger.info(f"Config file: {args.config}")
    logger.info(f"Resume: {args.resume}")
    logger.info(f"Log level: {args.log_level}")
    logger.info("="*80)
    
    # Load configuration
    try:
        config = load_config(args.config)
        
        # Override output directory
        config['output_dir'] = args.outdir
        
        # Override Neo4j settings if provided
        if args.neo4j_uri:
            config['neo4j']['uri'] = args.neo4j_uri
        if args.neo4j_password:
            config['neo4j']['password'] = args.neo4j_password
        
        logger.info(f"Configuration loaded from {args.config}")
        logger.info(f"Neo4j URI: {config['neo4j']['uri']}")
        logger.info(f"LLM Model: {config.get('llm_model', 'gpt-4')}")
        
    except Exception as e:
        logger.error(f"Failed to load configuration: {e}")
        sys.exit(1)
    
    # Initialize and run pipeline
    pipeline = None
    try:
        pipeline = NL2CypherPipeline(config)
        pipeline.run(csv_path=args.input, resume=args.resume)
        
        logger.info("\n" + "="*80)
        logger.info("Pipeline completed successfully!")
        logger.info(f"Results available in: {args.outdir}")
        logger.info("="*80)
        
    except KeyboardInterrupt:
        logger.warning("\nPipeline interrupted by user")
        logger.info("Checkpoint saved. Use --resume to continue.")
        sys.exit(1)
        
    except Exception as e:
        logger.error(f"Pipeline failed with error: {e}")
        import traceback
        logger.error(traceback.format_exc())
        sys.exit(1)
        
    finally:
        if pipeline:
            pipeline.close()


if __name__ == '__main__':
    main()
