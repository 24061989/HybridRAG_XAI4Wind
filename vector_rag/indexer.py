"""
Vector Index for Wind Turbine Maintenance QA

This module provides ChromaDB-based vector indexing with OpenAI embeddings
for the chunked corpus.

Features:
- Persistent storage in ./vector_db/
- OpenAI text-embedding-3-small embeddings
- Metadata filtering support
- Top-k retrieval with similarity scores
"""

import json
import logging
import os
from pathlib import Path
from typing import List, Dict, Any, Optional

import chromadb
from chromadb.config import Settings
from chromadb.utils import embedding_functions

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def get_openai_embedding_function(
    api_key: Optional[str] = None,
    model: str = "text-embedding-3-small"
) -> embedding_functions.OpenAIEmbeddingFunction:
    """
    Create an OpenAI embedding function for ChromaDB.

    Args:
        api_key: OpenAI API key (defaults to OPENAI_API_KEY env var)
        model: Embedding model name

    Returns:
        ChromaDB-compatible OpenAI embedding function
    """
    resolved_api_key = api_key or os.getenv("OPENAI_API_KEY")
    if not resolved_api_key:
        raise ValueError(
            "OpenAI API key required. Set OPENAI_API_KEY environment variable "
            "or pass api_key parameter."
        )

    return embedding_functions.OpenAIEmbeddingFunction(
        api_key=resolved_api_key,
        model_name=model
    )


class VectorIndex:
    """
    ChromaDB-based vector index for wind turbine maintenance chunks.

    Provides indexing and retrieval functionality with OpenAI embeddings.
    """

    COLLECTION_NAME = "wind_turbine_maintenance_v1"

    def __init__(
        self,
        persist_directory: str = "./vector_db",
        openai_api_key: Optional[str] = None,
        embedding_model: str = "text-embedding-3-small"
    ):
        """
        Initialize the vector index.

        Args:
            persist_directory: Directory for ChromaDB persistence
            openai_api_key: OpenAI API key for embeddings
            embedding_model: OpenAI embedding model name
        """
        self.persist_directory = Path(persist_directory)
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        self.embedding_model = embedding_model
        self.openai_api_key = openai_api_key

        # Initialize embedding function using ChromaDB's built-in
        self.embedding_fn = get_openai_embedding_function(
            api_key=openai_api_key,
            model=embedding_model
        )

        # Initialize ChromaDB client with persistence
        self.client = chromadb.PersistentClient(
            path=str(self.persist_directory),
            settings=Settings(
                anonymized_telemetry=False,
                allow_reset=True
            )
        )

        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=self.COLLECTION_NAME,
            embedding_function=self.embedding_fn,  # type: ignore[arg-type]
            metadata={"description": "Wind turbine maintenance documentation chunks"}
        )

        logger.info(
            f"Vector index initialized. Collection '{self.COLLECTION_NAME}' "
            f"has {self.collection.count()} documents."
        )

    def index_chunks(
        self,
        chunks_path: Path,
        batch_size: int = 100,
        reset_collection: bool = False
    ) -> int:
        """
        Index all chunks from a JSONL file.

        Args:
            chunks_path: Path to chunks_v2.jsonl
            batch_size: Number of chunks to index per batch
            reset_collection: If True, delete existing documents first

        Returns:
            Number of chunks indexed
        """
        logger.info(f"Indexing chunks from: {chunks_path}")

        if reset_collection:
            logger.info("Resetting collection...")
            self.client.delete_collection(self.COLLECTION_NAME)
            self.collection = self.client.create_collection(
                name=self.COLLECTION_NAME,
                embedding_function=self.embedding_fn,  # type: ignore[arg-type]
                metadata={"description": "Wind turbine maintenance documentation chunks"}
            )

        # Load chunks
        chunks = []
        with open(chunks_path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    chunks.append(json.loads(line))

        logger.info(f"Loaded {len(chunks)} chunks")

        # Index in batches
        total_indexed = 0
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i + batch_size]

            ids = [chunk['chunk_id'] for chunk in batch]
            documents = [chunk['text'] for chunk in batch]
            metadatas = []

            for chunk in batch:
                # Extract metadata - support both v1 (flat) and v2 (nested) formats
                nested_meta = chunk.get('metadata', {}) or {}

                # v2 chunks have source/type/section inside nested metadata
                metadata = {
                    'source': nested_meta.get('source', '') or chunk.get('source', ''),
                    'type': nested_meta.get('entity_type', '') or chunk.get('type', ''),
                    'section': nested_meta.get('section_title', '') or chunk.get('section', '') or '',
                }

                # Add page_estimate if available (v1 top-level or v2 nested)
                page_est = nested_meta.get('page_estimate') or chunk.get('page_estimate')
                if page_est:
                    metadata['page_estimate'] = page_est

                # Flatten nested metadata into ChromaDB-compatible fields
                for key, value in nested_meta.items():
                    # Skip keys we already handled above
                    if key in ('source', 'entity_type', 'section_title', 'page_estimate'):
                        continue
                    # ChromaDB only supports str, int, float, bool
                    if isinstance(value, (str, int, float, bool)):
                        metadata[key] = value
                    elif isinstance(value, list):
                        metadata[key] = ', '.join(str(v) for v in value)

                metadatas.append(metadata)

            # Add to collection
            try:
                self.collection.add(
                    ids=ids,
                    documents=documents,
                    metadatas=metadatas
                )
                total_indexed += len(batch)
                logger.info(f"Indexed batch {i // batch_size + 1}: {total_indexed}/{len(chunks)} chunks")

            except Exception as e:
                logger.error(f"Error indexing batch {i // batch_size + 1}: {e}")
                raise

        logger.info(f"Indexing complete. Total: {total_indexed} chunks")
        return total_indexed

    def retrieve_chunks(
        self,
        query: str,
        top_k: int = 5,
        source_filter: Optional[str] = None,
        type_filter: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        Retrieve the most relevant chunks for a query.

        Args:
            query: Query text
            top_k: Number of chunks to retrieve
            source_filter: Filter by source ('manual', 'scada', 'kg')
            type_filter: Filter by type ('section', 'feature', 'alarm', 'action')

        Returns:
            List of dictionaries with chunk data and similarity scores
        """
        # Build where filter
        where_filter: Optional[Dict[str, Any]] = None
        if source_filter or type_filter:
            conditions: List[Dict[str, str]] = []
            if source_filter:
                conditions.append({"source": source_filter})
            if type_filter:
                conditions.append({"type": type_filter})

            if len(conditions) == 1:
                where_filter = conditions[0]
            else:
                where_filter = {"$and": conditions}

        # Query the collection
        try:
            results = self.collection.query(
                query_texts=[query],
                n_results=top_k,
                where=where_filter,  # type: ignore[arg-type]
                include=["documents", "metadatas", "distances"]
            )
        except Exception as e:
            logger.error(f"Retrieval error: {e}")
            return []

        # Format results
        retrieved_chunks = []
        if results['ids'] and results['ids'][0]:
            for i, chunk_id in enumerate(results['ids'][0]):
                chunk_data = {
                    'chunk_id': chunk_id,
                    'text': results['documents'][0][i] if results['documents'] else '',
                    'distance': results['distances'][0][i] if results['distances'] else None,
                    'similarity': 1 - results['distances'][0][i] if results['distances'] else None,
                }

                # Add metadata
                if results['metadatas'] and results['metadatas'][0]:
                    chunk_data['metadata'] = results['metadatas'][0][i]

                retrieved_chunks.append(chunk_data)

        return retrieved_chunks

    def get_collection_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the indexed collection.

        Returns:
            Dictionary with collection statistics
        """
        count = self.collection.count()

        # Sample some documents to get source distribution
        if count > 0:
            sample_size = min(count, 1000)
            sample = self.collection.get(
                limit=sample_size,
                include=["metadatas"]
            )

            source_counts: Dict[str, int] = {}
            type_counts: Dict[str, int] = {}

            metadatas = sample.get('metadatas') or []
            for metadata in metadatas:
                if metadata is None:
                    continue
                source = metadata.get('source', 'unknown')
                doc_type = metadata.get('type', 'unknown')

                source_counts[source] = source_counts.get(source, 0) + 1
                type_counts[doc_type] = type_counts.get(doc_type, 0) + 1

            return {
                'total_chunks': count,
                'source_distribution': source_counts,
                'type_distribution': type_counts
            }

        return {'total_chunks': 0}

    def delete_collection(self):
        """Delete the entire collection."""
        logger.warning(f"Deleting collection: {self.COLLECTION_NAME}")
        self.client.delete_collection(self.COLLECTION_NAME)


def create_index(
    chunks_path: str = "vector_rag/chunks_v2.jsonl",
    persist_directory: str = "./vector_db",
    openai_api_key: Optional[str] = None,
    reset: bool = False
) -> VectorIndex:
    """
    Convenience function to create and populate the vector index.

    Args:
        chunks_path: Path to chunks_v2.jsonl
        persist_directory: Directory for ChromaDB persistence
        openai_api_key: OpenAI API key
        reset: If True, reset existing collection

    Returns:
        Initialized and populated VectorIndex
    """
    index = VectorIndex(
        persist_directory=persist_directory,
        openai_api_key=openai_api_key
    )

    chunks_file = Path(chunks_path)
    if chunks_file.exists():
        index.index_chunks(chunks_file, reset_collection=reset)
    else:
        logger.warning(f"Chunks file not found: {chunks_path}")

    return index


def main():
    """Main entry point for indexing."""
    import argparse

    parser = argparse.ArgumentParser(
        description='Create vector index from chunks'
    )
    parser.add_argument(
        '--chunks',
        type=str,
        default='vector_rag/chunks_v2.jsonl',
        help='Path to chunks JSONL file'
    )
    parser.add_argument(
        '--persist-dir',
        type=str,
        default='./vector_db',
        help='Directory for ChromaDB persistence'
    )
    parser.add_argument(
        '--reset',
        action='store_true',
        help='Reset existing collection before indexing'
    )
    parser.add_argument(
        '--stats',
        action='store_true',
        help='Print collection statistics'
    )
    parser.add_argument(
        '--test-query',
        type=str,
        help='Run a test query'
    )

    args = parser.parse_args()

    index = VectorIndex(persist_directory=args.persist_dir)

    if args.stats:
        stats = index.get_collection_stats()
        print("\nCollection Statistics:")
        print(f"  Total chunks: {stats['total_chunks']}")
        if stats['total_chunks'] > 0:
            print(f"  Source distribution: {stats.get('source_distribution', {})}")
            print(f"  Type distribution: {stats.get('type_distribution', {})}")
        return

    # Index chunks
    chunks_file = Path(args.chunks)
    if chunks_file.exists():
        count = index.index_chunks(chunks_file, reset_collection=args.reset)
        print(f"\nIndexed {count} chunks successfully!")
    else:
        print(f"Error: Chunks file not found: {args.chunks}")
        return

    # Test query if provided
    if args.test_query:
        print(f"\nTest query: '{args.test_query}'")
        results = index.retrieve_chunks(args.test_query, top_k=3)
        print(f"Found {len(results)} results:")
        for i, result in enumerate(results):
            print(f"\n--- Result {i + 1} (similarity: {result.get('similarity', 'N/A'):.4f}) ---")
            print(f"ID: {result['chunk_id']}")
            print(f"Source: {result.get('metadata', {}).get('source', 'N/A')}")
            print(f"Text preview: {result['text'][:200]}...")


if __name__ == '__main__':
    main()
