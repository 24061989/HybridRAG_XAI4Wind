"""Configuration management with YAML loading and environment variable support."""

import os
import re
from pathlib import Path
from typing import Any, Dict, Optional

import yaml
from pydantic import BaseModel, Field, field_validator


class LLMConfig(BaseModel):
    """LLM configuration."""
    api_key: str = Field(default="")
    model: str = Field(default="gpt-4o")
    temperature: float = Field(default=0.0)
    max_tokens: int = Field(default=4096)


class Neo4jConfig(BaseModel):
    """Neo4j connection configuration."""
    uri: str = Field(default="bolt://localhost:7687")
    user: str = Field(default="neo4j")
    password: str = Field(default="123456789")


class SchemaConfig(BaseModel):
    """Schema source configuration."""
    source: str = Field(default="schema_file")  # "schema_file" or "neo4j_export"
    path: str = Field(default="")
    
    @field_validator("source")
    @classmethod
    def validate_source(cls, v: str) -> str:
        if v not in ("schema_file", "neo4j_export"):
            raise ValueError(f"source must be 'schema_file' or 'neo4j_export', got: {v}")
        return v


class PipelineConfig(BaseModel):
    """Pipeline execution settings."""
    max_retries: int = Field(default=3)
    query_limit: int = Field(default=100)
    timeout: int = Field(default=30)


class RepairConfig(BaseModel):
    """Repair loop configuration."""
    enable_repeated_pattern_detection: bool = Field(default=True)
    enable_unlabeled_target_fallback: bool = Field(default=True)
    enable_concept_family_lock: bool = Field(default=True)
    max_repair_attempts: int = Field(default=5)


class Config(BaseModel):
    """Main configuration container."""
    llm: LLMConfig = Field(default_factory=LLMConfig)
    neo4j: Neo4jConfig = Field(default_factory=Neo4jConfig)
    schema_config: SchemaConfig = Field(default_factory=SchemaConfig, alias="schema")
    pipeline: PipelineConfig = Field(default_factory=PipelineConfig)
    repair: RepairConfig = Field(default_factory=RepairConfig)
    
    model_config = {"populate_by_name": True}


def _resolve_env_vars(value: Any) -> Any:
    """Recursively resolve environment variables in config values.
    
    Supports ${VAR_NAME} and ${VAR_NAME:-default} syntax.
    """
    if isinstance(value, str):
        # Pattern: ${VAR_NAME} or ${VAR_NAME:-default}
        pattern = r'\$\{([^}:]+)(?::-([^}]*))?\}'
        
        def replace_var(match):
            var_name = match.group(1)
            default = match.group(2) if match.group(2) is not None else ""
            return os.environ.get(var_name, default)
        
        return re.sub(pattern, replace_var, value)
    elif isinstance(value, dict):
        return {k: _resolve_env_vars(v) for k, v in value.items()}
    elif isinstance(value, list):
        return [_resolve_env_vars(item) for item in value]
    return value


def load_config(config_path: str) -> Config:
    """Load configuration from YAML file with environment variable support.
    
    Args:
        config_path: Path to the YAML configuration file.
        
    Returns:
        Validated Config object.
        
    Raises:
        FileNotFoundError: If config file doesn't exist.
        ValueError: If config validation fails.
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    
    with open(path, "r") as f:
        raw_config = yaml.safe_load(f)
    
    if raw_config is None:
        raw_config = {}
    
    # Resolve environment variables
    resolved_config = _resolve_env_vars(raw_config)
    
    # Validate and create Config object
    return Config(**resolved_config)


def create_default_config() -> Config:
    """Create a default configuration with environment variables."""
    return Config(
        llm=LLMConfig(
            api_key=os.environ.get("OPENAI_API_KEY", ""),
            model="gpt-4o"
        ),
        neo4j=Neo4jConfig(
            uri=os.environ.get("NEO4J_URI", "bolt://localhost:7687"),
            user=os.environ.get("NEO4J_USER", "neo4j"),
            password=os.environ.get("NEO4J_PASSWORD", "")
        ),
        schema=SchemaConfig(source="schema_file", path=""),
        pipeline=PipelineConfig(),
        repair=RepairConfig()
    )
