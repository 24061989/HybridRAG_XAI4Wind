"""Neo4j execution module for running Cypher queries."""
import time
import logging
from typing import Dict, Any, List
from neo4j import GraphDatabase, Driver
from neo4j.exceptions import Neo4jError

logger = logging.getLogger(__name__)


class Neo4jExecutor:
    """Execute Cypher queries against Neo4j database."""
    
    def __init__(self, uri: str, username: str, password: str, database: str = "neo4j"):
        """Initialize Neo4j executor.
        
        Args:
            uri: Neo4j bolt URI
            username: Neo4j username
            password: Neo4j password
            database: Neo4j database name
        """
        self.uri = uri
        self.username = username
        self.password = password
        self.database = database
        self.driver: Driver = None
        self._connect()
    
    def _connect(self):
        """Establish connection to Neo4j."""
        try:
            self.driver = GraphDatabase.driver(
                self.uri,
                auth=(self.username, self.password)
            )
            # Test connection
            with self.driver.session(database=self.database) as session:
                session.run("RETURN 1")
            logger.info(f"Connected to Neo4j at {self.uri}")
        except Exception as e:
            logger.error(f"Failed to connect to Neo4j: {e}")
            raise
    
    def execute_cypher(self, cypher: str, timeout: int = 30) -> Dict[str, Any]:
        """Execute a Cypher query and return results.
        
        Args:
            cypher: Cypher query to execute
            timeout: Query timeout in seconds
        
        Returns:
            Dictionary with:
                - status: 'OK' | 'EMPTY' | 'ERROR'
                - records: List of result records (if OK)
                - runtime: Execution time in seconds
                - record_count: Number of records returned
                - error_message: Error message (if ERROR)
                - error_type: Error type (if ERROR)
                - warnings: List of server warnings/notifications
        """
        result = {
            'status': 'ERROR',
            'records': [],
            'runtime': 0.0,
            'record_count': 0,
            'error_message': None,
            'error_type': None,
            'warnings': []
        }
        
        start_time = time.time()
        
        try:
            with self.driver.session(database=self.database) as session:
                # Execute query with timeout
                query_result = session.run(cypher, timeout=timeout)
                
                # Fetch all records
                records = list(query_result)
                result['records'] = records
                result['record_count'] = len(records)
                
                # Get summary and notifications
                summary = query_result.consume()
                if hasattr(summary, 'notifications') and summary.notifications:
                    result['warnings'] = [
                        f"{n.title}: {n.description}" for n in summary.notifications
                    ]
                
                # Set status
                if result['record_count'] == 0:
                    result['status'] = 'EMPTY'
                else:
                    result['status'] = 'OK'
                
        except Neo4jError as e:
            result['status'] = 'ERROR'
            result['error_message'] = str(e)
            result['error_type'] = e.__class__.__name__
            logger.error(f"Neo4j error executing query: {e}")
        except Exception as e:
            result['status'] = 'ERROR'
            result['error_message'] = str(e)
            result['error_type'] = e.__class__.__name__
            logger.error(f"Unexpected error executing query: {e}")
        finally:
            result['runtime'] = time.time() - start_time
        
        return result
    
    def fetch_schema(self) -> Dict[str, Any]:
        """Fetch Neo4j database schema.
        
        Returns:
            Dictionary with:
                - node_labels: List of node labels
                - relationship_types: List of relationship types
                - properties: Dictionary mapping labels/types to properties
        """
        schema = {
            'node_labels': [],
            'relationship_types': [],
            'properties': {}
        }
        
        try:
            with self.driver.session(database=self.database) as session:
                # Get node labels
                result = session.run("CALL db.labels()")
                schema['node_labels'] = [record['label'] for record in result]
                
                # Get relationship types
                result = session.run("CALL db.relationshipTypes()")
                schema['relationship_types'] = [record['relationshipType'] for record in result]
                
                # Get property keys for each node label
                for label in schema['node_labels']:
                    query = f"MATCH (n:{label}) RETURN keys(n) as props LIMIT 100"
                    result = session.run(query)
                    props_set = set()
                    for record in result:
                        if record['props']:
                            props_set.update(record['props'])
                    schema['properties'][label] = sorted(list(props_set))
                
                # Get property keys for each relationship type
                for rel_type in schema['relationship_types']:
                    query = f"MATCH ()-[r:{rel_type}]->() RETURN keys(r) as props LIMIT 100"
                    result = session.run(query)
                    props_set = set()
                    for record in result:
                        if record['props']:
                            props_set.update(record['props'])
                    schema['properties'][rel_type] = sorted(list(props_set))
                
            logger.info("Schema fetched successfully")
        except Exception as e:
            logger.error(f"Failed to fetch schema: {e}")
        
        return schema
    
    def close(self):
        """Close Neo4j connection."""
        if self.driver:
            self.driver.close()
            logger.info("Neo4j connection closed")
