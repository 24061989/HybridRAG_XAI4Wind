"""Neo4j query execution module."""

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from neo4j import GraphDatabase
from neo4j.exceptions import (
    AuthError,
    ClientError,
    DatabaseError,
    Neo4jError,
    ServiceUnavailable,
    TransientError,
)

from ..config import Neo4jConfig

logger = logging.getLogger(__name__)


@dataclass
class ExecutionResult:
    """Result of Cypher query execution."""
    success: bool = False
    records: List[Dict[str, Any]] = field(default_factory=list)
    record_count: int = 0
    execution_time_ms: float = 0.0
    error: Optional[str] = None
    error_type: Optional[str] = None
    
    @property
    def is_empty(self) -> bool:
        """Check if result is empty."""
        return self.record_count == 0
    
    def has_label(self, label: str) -> bool:
        """Check if any returned node has the specified label."""
        for record in self.records:
            for value in record.values():
                if isinstance(value, dict) and "labels" in value:
                    if label in value["labels"]:
                        return True
        return False
    
    def has_label_prefix(self, prefix: str) -> bool:
        """Check if any returned node has a label starting with prefix."""
        for record in self.records:
            for value in record.values():
                if isinstance(value, dict) and "labels" in value:
                    for lbl in value["labels"]:
                        if lbl.startswith(prefix):
                            return True
        return False


class Neo4jRunner:
    """Executes Cypher queries against Neo4j."""
    
    def __init__(self, config: Neo4jConfig):
        """Initialize Neo4j runner.
        
        Args:
            config: Neo4j connection configuration.
        """
        self.config = config
        self._driver = None
    
    def connect(self) -> None:
        """Establish connection to Neo4j."""
        if self._driver is None:
            logger.info(f"Connecting to Neo4j at {self.config.uri}")
            self._driver = GraphDatabase.driver(
                self.config.uri,
                auth=(self.config.user, self.config.password)
            )
            # Verify connectivity
            self._driver.verify_connectivity()
            logger.info("Neo4j connection established")
    
    def close(self) -> None:
        """Close the Neo4j connection."""
        if self._driver:
            self._driver.close()
            self._driver = None
            logger.info("Neo4j connection closed")
    
    def execute(self, cypher: str, timeout: int = 30) -> ExecutionResult:
        """Execute a Cypher query.
        
        Args:
            cypher: Cypher query to execute.
            timeout: Query timeout in seconds.
            
        Returns:
            ExecutionResult with records or error information.
        """
        if self._driver is None:
            self.connect()
        
        start_time = time.time()
        result = ExecutionResult()
        
        try:
            with self._driver.session() as session:
                logger.debug(f"Executing Cypher: {cypher[:200]}...")
                
                query_result = session.run(cypher, timeout=timeout)
                records = []
                
                for record in query_result:
                    record_dict = {}
                    for key in record.keys():
                        value = record[key]
                        record_dict[key] = self._serialize_value(value)
                    records.append(record_dict)
                
                result.success = True
                result.records = records
                result.record_count = len(records)
                
        except ClientError as e:
            result.error = str(e)
            result.error_type = self._classify_error(e)
            logger.warning(f"Client error: {result.error_type} - {e}")
            
        except TransientError as e:
            result.error = str(e)
            result.error_type = "transient_error"
            logger.warning(f"Transient error: {e}")
            
        except ServiceUnavailable as e:
            result.error = str(e)
            result.error_type = "connection_error"
            logger.error(f"Service unavailable: {e}")
            
        except AuthError as e:
            result.error = str(e)
            result.error_type = "auth_error"
            logger.error(f"Authentication error: {e}")
            
        except (DatabaseError, Neo4jError) as e:
            result.error = str(e)
            result.error_type = "database_error"
            logger.error(f"Database error: {e}")
            
        except Exception as e:
            result.error = str(e)
            result.error_type = "unknown_error"
            logger.error(f"Unexpected error: {e}")
        
        result.execution_time_ms = (time.time() - start_time) * 1000
        logger.info(f"Execution completed: success={result.success}, "
                   f"records={result.record_count}, time={result.execution_time_ms:.1f}ms")
        
        return result
    
    def _serialize_value(self, value: Any) -> Any:
        """Serialize Neo4j value to JSON-compatible format."""
        if value is None:
            return None
        
        # Handle Neo4j Node
        if hasattr(value, 'labels') and hasattr(value, 'id'):
            return {
                "_type": "node",
                "id": value.id,
                "labels": list(value.labels),
                "properties": dict(value)
            }
        
        # Handle Neo4j Relationship
        if hasattr(value, 'type') and hasattr(value, 'start_node'):
            return {
                "_type": "relationship",
                "id": value.id,
                "type": value.type,
                "properties": dict(value)
            }
        
        # Handle Neo4j Path
        if hasattr(value, 'nodes') and hasattr(value, 'relationships'):
            return {
                "_type": "path",
                "nodes": [self._serialize_value(n) for n in value.nodes],
                "relationships": [self._serialize_value(r) for r in value.relationships]
            }
        
        # Handle lists
        if isinstance(value, list):
            return [self._serialize_value(v) for v in value]
        
        # Handle dicts
        if isinstance(value, dict):
            return {k: self._serialize_value(v) for k, v in value.items()}
        
        # Return primitives as-is
        return value
    
    def _classify_error(self, error: ClientError) -> str:
        """Classify Neo4j client error."""
        error_str = str(error).lower()
        
        if "syntax" in error_str:
            return "syntax_error"
        elif "type" in error_str and "error" in error_str:
            return "type_error"
        elif "unknown" in error_str and ("label" in error_str or "relationship" in error_str):
            return "schema_violation"
        elif "property" in error_str:
            return "property_error"
        elif "timeout" in error_str:
            return "timeout"
        else:
            return "client_error"
    
    def test_connection(self) -> bool:
        """Test if connection is working."""
        try:
            self.connect()
            result = self.execute("RETURN 1 as test")
            return result.success
        except Exception as e:
            logger.error(f"Connection test failed: {e}")
            return False
    
    def __enter__(self):
        """Context manager entry."""
        self.connect()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close()
