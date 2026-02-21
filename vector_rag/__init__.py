"""
Vector RAG Pipeline for Wind Turbine Maintenance QA

This package provides a complete vector-based RAG pipeline for evaluating
question-answering on wind turbine maintenance documents.

Modules:
    - corpus_builder: Processes source documents into chunks for indexing
    - indexer: Creates and manages the ChromaDB vector index
    - answer_generator: Generates answers using configurable LLM (OpenAI or Anthropic)
    - evaluator: Evaluates answers using LLM-as-judge and various metrics
"""

from .corpus_builder import CorpusBuilder, CorpusBuilderV2, Chunk, ChunkV2
from .indexer import VectorIndex, create_index
from .answer_generator import (
    AnswerGenerator,
    AnswerResult,
    Citation,
    LLMProvider
)
from .evaluator import (
    VectorRAGEvaluator,
    generate_results_summary,
    print_results_summary
)

__all__ = [
    'CorpusBuilder',
    'CorpusBuilderV2',
    'Chunk',
    'ChunkV2',
    'VectorIndex',
    'create_index',
    'AnswerGenerator',
    'AnswerResult',
    'Citation',
    'LLMProvider',
    'VectorRAGEvaluator',
    'generate_results_summary',
    'print_results_summary'
]
