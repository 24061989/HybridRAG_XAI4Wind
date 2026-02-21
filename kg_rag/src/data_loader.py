"""Data ingestion module for loading and validating CSV data."""
import pandas as pd
import hashlib
import logging
from typing import Tuple, Optional

logger = logging.getLogger(__name__)


class DataLoader:
    """Load and validate CSV data with robust column detection."""
    
    QUESTION_CANDIDATES = ['question', 'query', 'nl_question', 'user_query']
    CODE_CANDIDATES = ['code', 'expected_cypher', 'gold_cypher', 'cypher']
    
    def __init__(self, csv_path: str):
        """Initialize data loader.
        
        Args:
            csv_path: Path to CSV file
        """
        self.csv_path = csv_path
        self.df = None
        self.question_col = None
        self.code_col = None
    
    def load(self) -> pd.DataFrame:
        """Load CSV and perform column detection and validation.
        
        Returns:
            DataFrame with validated data and row_id column
        """
        logger.info(f"Loading CSV from {self.csv_path}")
        self.df = pd.read_csv(self.csv_path)
        logger.info(f"Loaded {len(self.df)} rows")
        
        # Auto-detect columns
        self._detect_columns()
        
        # Add stable row_id
        self._add_row_id()
        
        # Validate data
        self._validate_data()
        
        logger.info(f"Data loaded successfully with {len(self.df)} valid rows")
        return self.df
    
    def _detect_columns(self):
        """Auto-detect question and code columns."""
        columns_lower = {col.lower(): col for col in self.df.columns}
        
        # Detect question column
        for candidate in self.QUESTION_CANDIDATES:
            if candidate in columns_lower:
                self.question_col = columns_lower[candidate]
                logger.info(f"Detected question column: {self.question_col}")
                break
        
        if not self.question_col:
            raise ValueError(
                f"Could not detect question column. Expected one of: {self.QUESTION_CANDIDATES}. "
                f"Found columns: {list(self.df.columns)}"
            )
        
        # Detect code column (optional)
        for candidate in self.CODE_CANDIDATES:
            if candidate in columns_lower:
                self.code_col = columns_lower[candidate]
                logger.info(f"Detected code column: {self.code_col}")
                break
        
        if not self.code_col:
            logger.warning(
                f"No expected Cypher column detected. Expected one of: {self.CODE_CANDIDATES}. "
                f"Will mark expected_missing=true for all rows."
            )
    
    def _add_row_id(self):
        """Add stable row_id based on hash of question and code."""
        if 'row_id' not in self.df.columns:
            def generate_row_id(row):
                question = str(row[self.question_col]) if self.question_col else ''
                code = str(row[self.code_col]) if self.code_col and self.code_col in row.index else ''
                hash_input = f"{question}|{code}"
                return hashlib.md5(hash_input.encode()).hexdigest()[:12]
            
            self.df['row_id'] = self.df.apply(generate_row_id, axis=1)
            logger.info("Generated row_id for all rows")
        else:
            logger.info("Using existing row_id column")
    
    def _validate_data(self):
        """Validate data quality."""
        # Check for empty questions
        if self.question_col:
            empty_questions = self.df[self.question_col].isna() | (self.df[self.question_col].str.strip() == '')
            if empty_questions.any():
                logger.warning(f"Found {empty_questions.sum()} rows with empty questions")
                self.df = self.df[~empty_questions].reset_index(drop=True)
        
        # Mark rows with missing expected cypher
        if self.code_col:
            self.df['expected_missing'] = self.df[self.code_col].isna() | (self.df[self.code_col].str.strip() == '')
        else:
            self.df['expected_missing'] = True
        
        missing_count = self.df['expected_missing'].sum()
        if missing_count > 0:
            logger.info(f"{missing_count} rows have missing expected Cypher")
    
    def get_question_col(self) -> str:
        """Get detected question column name."""
        return self.question_col
    
    def get_code_col(self) -> Optional[str]:
        """Get detected code column name."""
        return self.code_col
