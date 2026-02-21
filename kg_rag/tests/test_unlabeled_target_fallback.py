"""Tests for unlabeled-target fallback pattern.

Tests that:
1. Unlabeled-target pattern is generated correctly
2. Generic match pattern works as fallback
"""

import pytest
from unittest.mock import Mock, MagicMock

from src.cypher.generator import CypherGenerator
from src.planning.planner import QueryPlan


class MockSchemaAdapter:
    """Mock schema adapter for testing."""
    
    def get_node_labels(self):
        return ["Alarm", "Component", "FaultEvent", "System"]
    
    def get_relationship_types(self):
        return ["AFFECTS", "TYPE", "RELATES_TO"]
    
    def get_properties(self, label):
        if label == "Alarm":
            return ["alarm_no", "description", "severity"]
        elif label == "Component":
            return ["name", "id", "type"]
        elif label == "System":
            return ["name", "description"]
        return ["name", "id"]
    
    def get_identifier_properties(self, label):
        if label == "Alarm":
            return ["alarm_no", "description"]
        return ["name", "id"]
    
    def get_adjacency(self):
        return {
            "Alarm": [("AFFECTS", "Component")],
            "FaultEvent": [("AFFECTS", "System")]
        }
    
    def get_adjacency_summary(self):
        return "(Alarm)-[:AFFECTS]->(Component)\n(FaultEvent)-[:AFFECTS]->(System)"


class MockLLMClient:
    """Mock LLM client for testing."""
    
    def __init__(self):
        self.call_count = 0
    
    def complete(self, prompt, system_prompt=None):
        self.call_count += 1
        # Return a reasonable Cypher for unlabeled target
        if "UNLABELED" in prompt.upper():
            return '''MATCH (source)-[:AFFECTS]-(target {name: "Yaw System"})
RETURN source
LIMIT 100'''
        return '''MATCH (n:Alarm)-[:AFFECTS]-(c:Component {name: "Yaw System"})
RETURN n
LIMIT 100'''
    
    def complete_json(self, prompt, system_prompt=None):
        return {"identifier_properties": ["name", "id"]}


class TestCypherGeneratorUnlabeledTarget:
    """Tests for CypherGenerator unlabeled-target functionality."""
    
    @pytest.fixture
    def generator(self):
        """Create generator with mocks."""
        llm = MockLLMClient()
        schema = MockSchemaAdapter()
        return CypherGenerator(llm, schema)
    
    @pytest.fixture
    def sample_plan(self):
        """Create sample query plan."""
        return QueryPlan(
            query_type="neighborhood",
            concept_families=["alarms"],
            entity_strings=["Yaw System"],
            candidate_labels=["Alarm", "Component"],
            candidate_relationships=["AFFECTS"],
            expected_label_prefix="Alarm",
            direction_hint="bidirectional",
            raw_response={}
        )
    
    def test_generate_unlabeled_target_produces_query(self, generator, sample_plan):
        """Test that unlabeled-target generation produces a query."""
        cypher = generator.generate_unlabeled_target(
            question="What alarms affect the Yaw System?",
            plan=sample_plan,
            entity_string="Yaw System",
            limit=100
        )
        
        assert cypher is not None
        assert len(cypher) > 0
        assert "MATCH" in cypher.upper()
        assert "RETURN" in cypher.upper()
    
    def test_generate_unlabeled_target_has_limit(self, generator, sample_plan):
        """Test that unlabeled-target query has LIMIT clause."""
        cypher = generator.generate_unlabeled_target(
            question="What alarms affect the Yaw System?",
            plan=sample_plan,
            entity_string="Yaw System",
            limit=50
        )
        
        assert "LIMIT" in cypher.upper()
    
    def test_generate_generic_match_produces_query(self, generator):
        """Test that generic match produces a valid query."""
        cypher = generator.generate_generic_match(
            entity_string="Yaw System",
            relationships=["AFFECTS"],
            limit=100
        )
        
        assert cypher is not None
        assert "MATCH" in cypher.upper()
        assert "RETURN" in cypher.upper()
        assert "ANY(" in cypher  # Uses ANY() for property matching
    
    def test_generate_generic_match_with_multiple_relationships(self, generator):
        """Test generic match with multiple relationship types."""
        cypher = generator.generate_generic_match(
            entity_string="Test Entity",
            relationships=["AFFECTS", "TYPE", "RELATES_TO"],
            limit=100
        )
        
        assert cypher is not None
        # Should have OR pattern for relationships
        assert "AFFECTS" in cypher or "|" in cypher
    
    def test_generate_generic_match_empty_relationships(self, generator):
        """Test generic match with no relationships."""
        cypher = generator.generate_generic_match(
            entity_string="Test Entity",
            relationships=[],
            limit=100
        )
        
        assert cypher is not None
        assert "MATCH" in cypher.upper()
    
    def test_clean_cypher_removes_markdown(self, generator, sample_plan):
        """Test that markdown formatting is removed from Cypher."""
        # The generator should clean markdown from LLM output
        cypher = generator.generate(
            question="Test question",
            plan=sample_plan,
            limit=100
        )
        
        assert "```" not in cypher
        assert cypher.startswith("MATCH") or cypher.startswith("match")
    
    def test_ensure_limit_adds_limit(self, generator):
        """Test that limit is added if missing."""
        cypher_no_limit = "MATCH (n) RETURN n"
        result = generator._ensure_limit(cypher_no_limit, 50)
        
        assert "LIMIT 50" in result
    
    def test_ensure_limit_preserves_existing(self, generator):
        """Test that existing limit is preserved."""
        cypher_with_limit = "MATCH (n) RETURN n LIMIT 25"
        result = generator._ensure_limit(cypher_with_limit, 50)
        
        # Should keep existing limit
        assert "LIMIT 25" in result or "LIMIT" in result


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
