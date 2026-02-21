"""Abstract base class for schema adapters."""

from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Set, Tuple


class SchemaAdapter(ABC):
    """Abstract interface for schema adapters.
    
    Schema adapters parse different schema formats and provide
    a unified interface for accessing schema information.
    """
    
    @abstractmethod
    def get_node_labels(self) -> List[str]:
        """Get all node labels in the schema.
        
        Returns:
            List of node label strings.
        """
        pass
    
    @abstractmethod
    def get_relationship_types(self) -> List[str]:
        """Get all relationship types in the schema.
        
        Returns:
            List of relationship type strings.
        """
        pass
    
    @abstractmethod
    def get_properties(self, label: str) -> List[str]:
        """Get properties for a specific node label.
        
        Args:
            label: Node label to get properties for.
            
        Returns:
            List of property names.
        """
        pass
    
    @abstractmethod
    def get_adjacency(self) -> Dict[str, List[Tuple[str, str]]]:
        """Get adjacency information (label-to-label connections).
        
        Returns:
            Dictionary mapping source label to list of (relationship, target_label) tuples.
        """
        pass
    
    def get_identifier_properties(self, label: str) -> List[str]:
        """Get likely identifier properties for a label.
        
        Default implementation returns common identifier property names
        that exist in the label's properties.
        
        Args:
            label: Node label to get identifiers for.
            
        Returns:
            List of property names likely to be identifiers.
        """
        common_identifiers = ["name", "id", "title", "code", "identifier", "details", "description"]
        props = self.get_properties(label)
        return [p for p in common_identifiers if p in props]
    
    def get_all_properties(self) -> Dict[str, List[str]]:
        """Get all properties for all labels.
        
        Returns:
            Dictionary mapping label to list of properties.
        """
        return {label: self.get_properties(label) for label in self.get_node_labels()}
    
    def get_adjacency_summary(self) -> str:
        """Get a human-readable summary of the adjacency graph.
        
        Returns:
            Formatted string describing label connections.
        """
        adj = self.get_adjacency()
        lines = []
        for source, connections in sorted(adj.items()):
            for rel, target in sorted(set(connections)):
                lines.append(f"({source})-[:{rel}]->({target})")
        return "\n".join(lines[:100])  # Limit for prompt size
    
    def label_exists(self, label: str) -> bool:
        """Check if a label exists in the schema."""
        return label in self.get_node_labels()
    
    def relationship_exists(self, rel_type: str) -> bool:
        """Check if a relationship type exists in the schema."""
        return rel_type in self.get_relationship_types()
    
    def property_exists(self, label: str, property_name: str) -> bool:
        """Check if a property exists for a label."""
        return property_name in self.get_properties(label)
    
    def get_labels_with_property(self, property_name: str) -> List[str]:
        """Get all labels that have a specific property."""
        return [label for label in self.get_node_labels() 
                if property_name in self.get_properties(label)]
    
    def get_connected_labels(self, label: str) -> Set[str]:
        """Get all labels connected to a given label."""
        adj = self.get_adjacency()
        connected = set()
        
        # Outgoing connections
        if label in adj:
            for _, target in adj[label]:
                connected.add(target)
        
        # Incoming connections
        for source, connections in adj.items():
            for _, target in connections:
                if target == label:
                    connected.add(source)
        
        return connected
