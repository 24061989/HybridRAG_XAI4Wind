"""Integration tests for the full pipeline."""
import pytest
import os

# Integration tests should be run with a live Neo4j instance
# Mark as integration tests
pytestmark = pytest.mark.integration


def test_pipeline_integration():
    """Test full pipeline integration (requires Neo4j)."""
    # This test requires a running Neo4j instance
    # Skip if NEO4J_URI is not set
    if 'NEO4J_URI' not in os.environ:
        pytest.skip("Neo4j connection not configured")
    
    # TODO: Implement full integration test
    # 1. Create test CSV
    # 2. Run pipeline
    # 3. Verify outputs
    pass
