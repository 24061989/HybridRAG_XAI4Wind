"""Schema adapter for NeoConverse-style schema JSON files."""

import json
import logging
from pathlib import Path
from typing import Dict, List, Set, Tuple

from .adapter_base import SchemaAdapter

logger = logging.getLogger(__name__)


class SchemaFileAdapter(SchemaAdapter):
    """Adapter for schema files in NeoConverse format.
    
    Expected format (X4I4Schema_NeoConverse_Style):
    [
      {
        "schema": [
          {
            "relationship": "REL_TYPE",
            "source": {"label": ["Label1"], "properties": ["prop1"]},
            "target": {"label": ["Label2"], "properties": ["prop2"]}
          },
          ...
        ]
      }
    ]
    """
    
    def __init__(self, file_path: str):
        """Initialize adapter from schema file.
        
        Args:
            file_path: Path to the schema JSON file.
        """
        self.file_path = Path(file_path)
        self._labels: Set[str] = set()
        self._relationships: Set[str] = set()
        self._properties: Dict[str, Set[str]] = {}
        self._adjacency: Dict[str, List[Tuple[str, str]]] = {}
        
        self._parse_schema()
    
    def _parse_schema(self) -> None:
        """Parse the schema file and extract metadata."""
        if not self.file_path.exists():
            raise FileNotFoundError(f"Schema file not found: {self.file_path}")
        
        with open(self.file_path, "r") as f:
            data = json.load(f)
        
        # Handle the nested structure
        schema_entries = []
        if isinstance(data, list) and len(data) > 0:
            if "schema" in data[0]:
                schema_entries = data[0]["schema"]
            else:
                schema_entries = data
        elif isinstance(data, dict) and "schema" in data:
            schema_entries = data["schema"]
        
        logger.info(f"Parsing {len(schema_entries)} schema entries")
        
        for entry in schema_entries:
            if "relationship" not in entry:
                continue
                
            rel_type = entry["relationship"]
            self._relationships.add(rel_type)
            
            # Process source
            if "source" in entry:
                source = entry["source"]
                source_labels = source.get("label", [])
                source_props = source.get("properties", [])
                
                for label in source_labels:
                    self._labels.add(label)
                    if label not in self._properties:
                        self._properties[label] = set()
                    self._properties[label].update(source_props)
            
            # Process target
            if "target" in entry:
                target = entry["target"]
                target_labels = target.get("label", [])
                target_props = target.get("properties", [])
                
                for label in target_labels:
                    self._labels.add(label)
                    if label not in self._properties:
                        self._properties[label] = set()
                    self._properties[label].update(target_props)
            
            # Build adjacency
            for src_label in source_labels:
                if src_label not in self._adjacency:
                    self._adjacency[src_label] = []
                for tgt_label in target_labels:
                    self._adjacency[src_label].append((rel_type, tgt_label))
        
        logger.info(f"Parsed schema: {len(self._labels)} labels, "
                   f"{len(self._relationships)} relationships")
    
    def get_node_labels(self) -> List[str]:
        """Get all node labels in the schema."""
        return sorted(self._labels)
    
    def get_relationship_types(self) -> List[str]:
        """Get all relationship types in the schema."""
        return sorted(self._relationships)
    
    def get_properties(self, label: str) -> List[str]:
        """Get properties for a specific node label."""
        return sorted(self._properties.get(label, set()))
    
    def get_adjacency(self) -> Dict[str, List[Tuple[str, str]]]:
        """Get adjacency information."""
        return self._adjacency.copy()
