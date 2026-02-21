"""Result parsing and normalization module for Neo4j results."""
import json
import logging
from typing import Dict, Any, List, Tuple, Optional, Union
from neo4j.graph import Node, Relationship, Path

logger = logging.getLogger(__name__)


class ResultParser:
    """Parse and normalize Neo4j results into canonical format."""
    
    def __init__(self, 
                 max_snippet_length: int = 500,
                 max_properties_per_node: int = 8,
                 max_string_length: int = 300,
                 max_list_items: int = 5,
                 include_null_properties: bool = True):
        """Initialize result parser.
        
        Args:
            max_snippet_length: Maximum length for snippet text
            max_properties_per_node: Maximum properties to include per node (default: 8)
            max_string_length: Maximum length for string values (default: 300)
            max_list_items: Maximum list items to show (default: 5)
            include_null_properties: Whether to include null properties (default: True)
        """
        self.max_snippet_length = max_snippet_length
        self.max_properties_per_node = max_properties_per_node
        self.max_string_length = max_string_length
        self.max_list_items = max_list_items
        self.include_null_properties = include_null_properties
    
    def parse_result(self, neo4j_result: Dict[str, Any]) -> Dict[str, Any]:
        """Parse Neo4j execution result into canonical format.
        
        Args:
            neo4j_result: Result from Neo4jExecutor.execute_cypher()
        
        Returns:
            Dictionary with:
                - normalized_json: Canonical JSON structure
                - shape_signature: Result shape signature
                - is_empty: Boolean
                - snippets: List of evidence snippets with stable IDs
                - metadata: Additional metadata
        """
        parsed = {
            'normalized_json': None,
            'shape_signature': 'error',
            'is_empty': True,
            'snippets': [],
            'metadata': {
                'node_ids': [],
                'rel_ids': [],
                'labels': [],
                'rel_types': []
            }
        }
        
        # Handle error status
        if neo4j_result['status'] == 'ERROR':
            parsed['shape_signature'] = 'error'
            parsed['normalized_json'] = {
                'error': neo4j_result['error_message'],
                'error_type': neo4j_result['error_type']
            }
            return parsed
        
        # Handle empty result
        if neo4j_result['status'] == 'EMPTY' or neo4j_result['record_count'] == 0:
            parsed['shape_signature'] = 'empty'
            parsed['normalized_json'] = []
            parsed['is_empty'] = True
            return parsed
        
        # Parse records
        records = neo4j_result['records']
        parsed['is_empty'] = False
        
        # Normalize records
        normalized_records = []
        for record in records:
            normalized_record = self._normalize_record(record)
            normalized_records.append(normalized_record)
        
        parsed['normalized_json'] = normalized_records
        
        # Determine shape signature
        parsed['shape_signature'] = self._determine_shape(normalized_records)
        
        # Generate snippets
        parsed['snippets'] = self._generate_snippets(normalized_records)
        
        # Extract metadata
        parsed['metadata'] = self._extract_metadata(normalized_records)
        
        return parsed
    
    def _normalize_record(self, record) -> Dict[str, Any]:
        """Normalize a single Neo4j record.
        
        Args:
            record: Neo4j record
        
        Returns:
            Normalized dictionary
        """
        normalized = {}
        
        for key in record.keys():
            value = record[key]
            normalized[key] = self._normalize_value(value)
        
        return normalized
    
    def _normalize_value(self, value: Any) -> Any:
        """Recursively normalize Neo4j value.
        
        Args:
            value: Neo4j value (can be Node, Relationship, Path, or scalar)
        
        Returns:
            Normalized value
        """
        if value is None:
            return None
        
        # Handle Node
        if isinstance(value, Node):
            return {
                'type': 'node',
                'id': value.id,
                'labels': sorted(list(value.labels)),
                'properties': dict(sorted(value.items()))
            }
        
        # Handle Relationship
        if isinstance(value, Relationship):
            return {
                'type': 'relationship',
                'id': value.id,
                'rel_type': value.type,
                'start_node': value.start_node.id,
                'end_node': value.end_node.id,
                'properties': dict(sorted(value.items()))
            }
        
        # Handle Path
        if isinstance(value, Path):
            nodes = []
            relationships = []
            for node in value.nodes:
                nodes.append(self._normalize_value(node))
            for rel in value.relationships:
                relationships.append(self._normalize_value(rel))
            return {
                'type': 'path',
                'nodes': nodes,
                'relationships': relationships
            }
        
        # Handle list
        if isinstance(value, (list, tuple)):
            return [self._normalize_value(v) for v in value]
        
        # Handle dict
        if isinstance(value, dict):
            return {k: self._normalize_value(v) for k, v in sorted(value.items())}
        
        # Handle scalars (int, float, str, bool)
        return value
    
    def _determine_shape(self, normalized_records: List[Dict]) -> str:
        """Determine shape signature of results.
        
        Args:
            normalized_records: List of normalized records
        
        Returns:
            Shape signature string
        """
        if not normalized_records:
            return 'empty'
        
        # Check first record to determine shape
        first_record = normalized_records[0]
        
        if len(first_record) == 1:
            key = list(first_record.keys())[0]
            value = first_record[key]
            
            if isinstance(value, dict):
                value_type = value.get('type', 'dict')
                if value_type == 'node':
                    return 'graph:node'
                elif value_type == 'relationship':
                    return 'graph:relationship'
                elif value_type == 'path':
                    return 'graph:path'
                else:
                    return 'dict'
            elif isinstance(value, list):
                return 'list'
            elif isinstance(value, str):
                return 'scalar:string'
            elif isinstance(value, (int, float)):
                return 'scalar:number'
            elif isinstance(value, bool):
                return 'scalar:boolean'
            else:
                return 'scalar:unknown'
        else:
            return 'record:multi_field'
    
    def _generate_snippets(self, normalized_records: List[Dict]) -> List[Dict[str, Any]]:
        """Generate evidence snippets with stable IDs.
        
        Args:
            normalized_records: List of normalized records
        
        Returns:
            List of snippet dictionaries
        """
        snippets = []
        
        for idx, record in enumerate(normalized_records):
            snippet_id = f"S{str(idx+1).zfill(3)}"
            snippet_text = self._render_snippet_text(record)
            
            snippet = {
                'snippet_id': snippet_id,
                'snippet_text': snippet_text,
                'source_type': 'KG',
                'metadata': self._extract_snippet_metadata(record)
            }
            
            snippets.append(snippet)
        
        return snippets
    
    def _render_snippet_text(self, record: Dict[str, Any]) -> str:
        """Render a record as human-readable snippet text with actual property values.
        
        Args:
            record: Normalized record
        
        Returns:
            Snippet text with property values
        """
        parts = []
        
        for key, value in record.items():
            if isinstance(value, dict) and value.get('type') == 'node':
                node_text = self._render_node_rich(value)
                parts.append(f"{key}: {node_text}")
            elif isinstance(value, dict) and value.get('type') == 'relationship':
                rel_text = self._render_relationship_rich(value)
                parts.append(f"{key}: {rel_text}")
            elif isinstance(value, dict) and value.get('type') == 'path':
                path_text = self._render_path_rich(value)
                parts.append(f"{key}: {path_text}")
            else:
                # Render scalar values with truncation
                parts.append(f"{key}: {self._format_value(value)}")
        
        snippet_text = "\n".join(parts)
        
        return snippet_text
    
    def _format_value(self, value: Any) -> str:
        """Format a value for snippet display with appropriate truncation.
        
        Args:
            value: Any value
        
        Returns:
            Formatted string representation
        """
        if value is None:
            return "null"
        
        if isinstance(value, bool):
            return str(value).lower()
        
        if isinstance(value, (int, float)):
            return str(value)
        
        if isinstance(value, str):
            if len(value) > self.max_string_length:
                return f'"{value[:self.max_string_length]}..."'
            return f'"{value}"'
        
        if isinstance(value, list):
            if len(value) == 0:
                return "[]"
            
            # Format list items
            formatted_items = []
            for i, item in enumerate(value[:self.max_list_items]):
                formatted_items.append(self._format_value(item))
            
            result = "[" + ", ".join(formatted_items)
            if len(value) > self.max_list_items:
                result += f", ... ({len(value) - self.max_list_items} more)]"
            else:
                result += "]"
            return result
        
        if isinstance(value, dict):
            # For nested dicts, show abbreviated
            keys = list(value.keys())[:3]
            return "{" + ", ".join(f"{k}: ..." for k in keys) + "}"
        
        return str(value)
    
    def _render_node_rich(self, node: Dict) -> str:
        """Render node with actual property values.
        
        Args:
            node: Normalized node dictionary
        
        Returns:
            Rich text representation
        """
        labels = ':'.join(node['labels']) if node['labels'] else 'Node'
        node_id = node.get('id', '?')
        props = node.get('properties', {})
        
        lines = [f"Node({labels}, id={node_id}):"]
        
        # Get top-K properties
        prop_count = 0
        for key, value in props.items():
            if prop_count >= self.max_properties_per_node:
                remaining = len(props) - prop_count
                lines.append(f"  ... ({remaining} more properties)")
                break
            
            # Skip null properties if configured
            if value is None and not self.include_null_properties:
                continue
            
            formatted_value = self._format_value(value)
            lines.append(f"  {key}={formatted_value}")
            prop_count += 1
        
        return "\n".join(lines)
    
    def _render_relationship_rich(self, rel: Dict) -> str:
        """Render relationship with actual property values.
        
        Args:
            rel: Normalized relationship dictionary
        
        Returns:
            Rich text representation
        """
        rel_type = rel.get('rel_type', 'UNKNOWN')
        rel_id = rel.get('id', '?')
        start_node = rel.get('start_node', '?')
        end_node = rel.get('end_node', '?')
        props = rel.get('properties', {})
        
        lines = [f"Relationship[:{rel_type}](id={rel_id}, {start_node}->{end_node}):"]
        
        if props:
            for key, value in list(props.items())[:5]:
                formatted_value = self._format_value(value)
                lines.append(f"  {key}={formatted_value}")
            if len(props) > 5:
                lines.append(f"  ... ({len(props) - 5} more properties)")
        else:
            lines.append("  (no properties)")
        
        return "\n".join(lines)
    
    def _render_path_rich(self, path: Dict) -> str:
        """Render path with actual node and relationship details.
        
        Args:
            path: Normalized path dictionary
        
        Returns:
            Rich text representation
        """
        nodes = path.get('nodes', [])
        rels = path.get('relationships', [])
        
        lines = ["Path:"]
        
        for i, node in enumerate(nodes):
            lines.append(f"  [{i}] {self._render_node_rich(node)}")
            if i < len(rels):
                rel = rels[i]
                rel_type = rel.get('rel_type', 'UNKNOWN')
                lines.append(f"  --[:{rel_type}]-->")
        
        return "\n".join(lines)
    
    # Legacy methods for backward compatibility
    def _render_node(self, node: Dict) -> str:
        """Render node as text (legacy, compact format)."""
        labels = ':'.join(node['labels']) if node['labels'] else 'Node'
        props = node['properties']
        name = props.get('name') or props.get('title') or props.get('id') or f"ID={node['id']}"
        if len(props) > 1:
            return f"({labels} {{{name}, ...}})"  
        else:
            return f"({labels} {{{name}}})"
    
    def _render_relationship(self, rel: Dict) -> str:
        """Render relationship as text (legacy, compact format)."""
        rel_type = rel['rel_type']
        props_str = ""
        if rel['properties']:
            props_str = f" {{{len(rel['properties'])} props}}"
        return f"[:{rel_type}{props_str}]"
    
    def _render_path(self, path: Dict) -> str:
        """Render path as text (legacy, compact format)."""
        nodes = path['nodes']
        rels = path['relationships']
        parts = []
        for i, node in enumerate(nodes):
            parts.append(self._render_node(node))
            if i < len(rels):
                parts.append("-" + self._render_relationship(rels[i]) + "->")
        return " ".join(parts)
    
    def _extract_snippet_metadata(self, record: Dict[str, Any]) -> Dict[str, Any]:
        """Extract metadata from a record.
        
        Args:
            record: Normalized record
        
        Returns:
            Metadata dictionary
        """
        metadata = {
            'node_ids': [],
            'rel_ids': [],
            'labels': [],
            'rel_types': []
        }
        
        for value in record.values():
            self._collect_metadata(value, metadata)
        
        return metadata
    
    def _collect_metadata(self, value: Any, metadata: Dict[str, Any]):
        """Recursively collect metadata from a value."""
        if isinstance(value, dict):
            if value.get('type') == 'node':
                metadata['node_ids'].append(value['id'])
                metadata['labels'].extend(value['labels'])
            elif value.get('type') == 'relationship':
                metadata['rel_ids'].append(value['id'])
                metadata['rel_types'].append(value['rel_type'])
            elif value.get('type') == 'path':
                for node in value.get('nodes', []):
                    self._collect_metadata(node, metadata)
                for rel in value.get('relationships', []):
                    self._collect_metadata(rel, metadata)
            else:
                for v in value.values():
                    self._collect_metadata(v, metadata)
        elif isinstance(value, list):
            for v in value:
                self._collect_metadata(v, metadata)
    
    def _extract_metadata(self, normalized_records: List[Dict]) -> Dict[str, Any]:
        """Extract overall metadata from all records.
        
        Args:
            normalized_records: List of normalized records
        
        Returns:
            Metadata dictionary
        """
        metadata = {
            'node_ids': [],
            'rel_ids': [],
            'labels': [],
            'rel_types': []
        }
        
        for record in normalized_records:
            for value in record.values():
                self._collect_metadata(value, metadata)
        
        # Deduplicate
        metadata['node_ids'] = list(set(metadata['node_ids']))
        metadata['rel_ids'] = list(set(metadata['rel_ids']))
        metadata['labels'] = list(set(metadata['labels']))
        metadata['rel_types'] = list(set(metadata['rel_types']))
        
        return metadata
    
    def generate_rich_snippets(self, normalized_records: List[Dict]) -> List[Dict[str, Any]]:
        """Generate rich snippets from normalized records with full property values.
        
        This method is designed for regenerating snippets from stored normalized JSON,
        without needing access to the original Neo4j database.
        
        Args:
            normalized_records: List of normalized record dictionaries
        
        Returns:
            List of snippet dictionaries with rich content
        """
        snippets = []
        
        for idx, record in enumerate(normalized_records):
            snippet_id = f"S{str(idx+1).zfill(3)}"
            snippet_text = self._render_snippet_text(record)
            
            snippet = {
                'snippet_id': snippet_id,
                'snippet_text': snippet_text,
                'source_type': 'KG',
                'metadata': self._extract_snippet_metadata(record)
            }
            
            snippets.append(snippet)
        
        return snippets
