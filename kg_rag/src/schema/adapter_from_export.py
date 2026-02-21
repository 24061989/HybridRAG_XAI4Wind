"""Schema adapter for full Neo4j graph export JSON files."""

import json
import logging
from pathlib import Path
from typing import Dict, List, Set, Tuple, Any

from .adapter_base import SchemaAdapter

logger = logging.getLogger(__name__)


class ExportAdapter(SchemaAdapter):
    """Adapter for Neo4j graph export files.
    
    Expected format (CompleteKG export):
    [
      {"type": "node", "id": "1", "labels": ["Label1"], "properties": {...}},
      {"type": "relationship", "label": "REL_TYPE", "start": {...}, "end": {...}},
      ...
    ]
    """
    
    def __init__(self, file_path: str):
        """Initialize adapter from export file.
        
        Args:
            file_path: Path to the export JSON file.
        """
        self.file_path = Path(file_path)
        self._labels: Set[str] = set()
        self._relationships: Set[str] = set()
        self._properties: Dict[str, Set[str]] = {}
        self._adjacency: Dict[str, List[Tuple[str, str]]] = {}
        self._sample_values: Dict[str, Dict[str, Any]] = {}  # label -> {prop: sample_value}
        
        self._parse_export()
    
    def _parse_export(self) -> None:
        """Parse the export file and extract schema metadata."""
        if not self.file_path.exists():
            raise FileNotFoundError(f"Export file not found: {self.file_path}")
        
        with open(self.file_path, "r",encoding='utf-8') as f:
            data = json.load(f)
        
        if not isinstance(data, list):
            raise ValueError("Export file must be a JSON array")
        
        logger.info(f"Parsing export with {len(data)} entries")
        
        for entry in data:
            entry_type = entry.get("type", "")
            
            if entry_type == "node":
                self._process_node(entry)
            elif entry_type == "relationship":
                self._process_relationship(entry)
        
        logger.info(f"Parsed export: {len(self._labels)} labels, "
                   f"{len(self._relationships)} relationships")
    
    def _process_node(self, entry: Dict) -> None:
        """Process a node entry from the export."""
        labels = entry.get("labels", [])
        properties = entry.get("properties", {})
        
        for label in labels:
            self._labels.add(label)
            
            if label not in self._properties:
                self._properties[label] = set()
            
            # Add property names
            prop_names = list(properties.keys())
            self._properties[label].update(prop_names)
            
            # Store sample values for identifier inference
            if label not in self._sample_values:
                self._sample_values[label] = {}
            for prop_name, prop_value in properties.items():
                if prop_name not in self._sample_values[label]:
                    # Store first encountered value as sample
                    if isinstance(prop_value, (str, int, float)):
                        self._sample_values[label][prop_name] = prop_value
    
    def _process_relationship(self, entry: Dict) -> None:
        """Process a relationship entry from the export."""
        rel_type = entry.get("label", "")
        if rel_type:
            self._relationships.add(rel_type)
        
        start_info = entry.get("start", {})
        end_info = entry.get("end", {})
        
        start_labels = start_info.get("labels", [])
        end_labels = end_info.get("labels", [])
        
        # Add labels from relationships
        for label in start_labels:
            self._labels.add(label)
        for label in end_labels:
            self._labels.add(label)
        
        # Build adjacency
        for src_label in start_labels:
            if src_label not in self._adjacency:
                self._adjacency[src_label] = []
            for tgt_label in end_labels:
                self._adjacency[src_label].append((rel_type, tgt_label))
    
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
    
    def get_sample_values(self, label: str) -> Dict[str, Any]:
        """Get sample property values for a label.
        
        Useful for identifier inference.
        """
        return self._sample_values.get(label, {})
