#!/usr/bin/env python3
"""Check Neo4j connection and display database info."""
import sys
from neo4j import GraphDatabase
from neo4j.exceptions import ServiceUnavailable

URI = "bolt://localhost:7687"
USERNAME = "neo4j"
PASSWORD = "123456789"
DATABASE = "neo4j"

print("Checking Neo4j connection...")
print(f"URI: {URI}")
print(f"Username: {USERNAME}")
print(f"Database: {DATABASE}")
print("-" * 60)

try:
    driver = GraphDatabase.driver(URI, auth=(USERNAME, PASSWORD))
    driver.verify_connectivity()
    print("✓ Neo4j connection successful!")
    
    # Get database info
    with driver.session(database=DATABASE) as session:
        # Count nodes
        result = session.run("MATCH (n) RETURN count(n) as node_count")
        node_count = result.single()["node_count"]
        print(f"  - Nodes in database: {node_count:,}")
        
        # Count relationships
        result = session.run("MATCH ()-[r]->() RETURN count(r) as rel_count")
        rel_count = result.single()["rel_count"]
        print(f"  - Relationships in database: {rel_count:,}")
        
        # Get node labels
        result = session.run("CALL db.labels()")
        labels = [record["label"] for record in result]
        print(f"  - Node labels: {', '.join(labels[:10])}" + 
              (f" (+{len(labels)-10} more)" if len(labels) > 10 else ""))
        
        # Get relationship types
        result = session.run("CALL db.relationshipTypes()")
        rel_types = [record["relationshipType"] for record in result]
        print(f"  - Relationship types: {', '.join(rel_types[:10])}" + 
              (f" (+{len(rel_types)-10} more)" if len(rel_types) > 10 else ""))
    
    driver.close()
    print("-" * 60)
    print("Neo4j is ready! You can now run the pipeline.")
    sys.exit(0)
    
except ServiceUnavailable as e:
    print("✗ Neo4j connection failed!")
    print(f"  Error: {e}")
    print("-" * 60)
    print("\nTroubleshooting:")
    print("1. Ensure Neo4j is running:")
    print("   - Docker: docker run -d -p 7687:7687 -p 7474:7474 -e NEO4J_AUTH=neo4j/123456789 neo4j")
    print("   - Service: sudo systemctl start neo4j")
    print("   - Local: neo4j start")
    print("\n2. Check firewall settings")
    print("\n3. Verify credentials in configs/default.yaml")
    sys.exit(1)
    
except Exception as e:
    print(f"✗ Unexpected error: {e}")
    sys.exit(1)
