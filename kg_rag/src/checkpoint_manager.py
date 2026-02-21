"""Checkpoint manager for saving and resuming pipeline progress."""
import os
import json
import logging
from typing import Dict, Any, Optional, List
from pathlib import Path

from .json_utils import to_jsonable, safe_json_dump

logger = logging.getLogger(__name__)


class CheckpointManager:
    """Manage pipeline checkpoints for resumability."""
    
    def __init__(self, checkpoint_dir: str, batch_size: int = 1):
        """Initialize checkpoint manager.
        
        Args:
            checkpoint_dir: Directory to store checkpoint files
            batch_size: Save checkpoint every N rows
        """
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.batch_size = batch_size
        self.checkpoint_file = self.checkpoint_dir / "checkpoint.json"
        self.results_file = self.checkpoint_dir / "partial_results.jsonl"
    
    def load_checkpoint(self) -> Optional[Dict[str, Any]]:
        """Load checkpoint if exists.
        
        Returns:
            Checkpoint data or None if no checkpoint exists
        """
        if self.checkpoint_file.exists():
            try:
                with open(self.checkpoint_file, 'r') as f:
                    checkpoint = json.load(f)
                logger.info(f"Loaded checkpoint: processed {checkpoint.get('last_row_index', 0)} rows")
                return checkpoint
            except Exception as e:
                logger.error(f"Failed to load checkpoint: {e}")
                return None
        return None
    
    def save_checkpoint(self, row_index: int, total_rows: int, metadata: Dict[str, Any] = None):
        """Save checkpoint.
        
        Args:
            row_index: Index of last processed row
            total_rows: Total number of rows
            metadata: Additional metadata to save
        """
        checkpoint = {
            'last_row_index': row_index,
            'total_rows': total_rows,
            'metadata': metadata or {}
        }
        
        try:
            with open(self.checkpoint_file, 'w') as f:
                safe_json_dump(checkpoint, f, indent=2)
            logger.debug(f"Checkpoint saved at row {row_index}")
        except Exception as e:
            logger.error(f"Failed to save checkpoint: {e}")
    
    def save_result(self, row_result: Dict[str, Any]):
        """Append row result to partial results file.
        
        Args:
            row_result: Result dictionary for a single row
        """
        try:
            with open(self.results_file, 'a') as f:
                f.write(json.dumps(to_jsonable(row_result)) + '\n')
        except Exception as e:
            logger.error(f"Failed to save result: {e}")
    
    def load_partial_results(self) -> List[Dict[str, Any]]:
        """Load all partial results.
        
        Returns:
            List of row results
        """
        results = []
        if self.results_file.exists():
            try:
                with open(self.results_file, 'r') as f:
                    for line in f:
                        if line.strip():
                            results.append(json.loads(line))
                logger.info(f"Loaded {len(results)} partial results")
            except Exception as e:
                logger.error(f"Failed to load partial results: {e}")
        return results
    
    def clear_checkpoint(self):
        """Clear checkpoint and partial results."""
        if self.checkpoint_file.exists():
            self.checkpoint_file.unlink()
        if self.results_file.exists():
            self.results_file.unlink()
        logger.info("Checkpoint cleared")
    
    def should_save(self, row_index: int) -> bool:
        """Check if checkpoint should be saved at this row.
        
        Args:
            row_index: Current row index
        
        Returns:
            True if checkpoint should be saved
        """
        return (row_index + 1) % self.batch_size == 0
