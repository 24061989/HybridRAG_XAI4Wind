"""Schema adapter module for parsing different schema formats."""
from .adapter_base import SchemaAdapter
from .adapter_from_schema_file import SchemaFileAdapter
from .adapter_from_export import ExportAdapter

__all__ = ["SchemaAdapter", "SchemaFileAdapter", "ExportAdapter"]


def create_adapter(source: str, path: str) -> SchemaAdapter:
    """Factory function to create appropriate schema adapter.
    
    Args:
        source: Schema source type ("schema_file" or "neo4j_export").
        path: Path to the schema/export file.
        
    Returns:
        Configured SchemaAdapter instance.
        
    Raises:
        ValueError: If source type is unknown.
    """
    if source == "schema_file":
        return SchemaFileAdapter(path)
    elif source == "neo4j_export":
        return ExportAdapter(path)
    else:
        raise ValueError(f"Unknown schema source: {source}")
