"""JSON serialization utilities for handling numpy/pandas types."""
import json
import logging
from typing import Any
import numpy as np
import pandas as pd
from dataclasses import is_dataclass, asdict

logger = logging.getLogger(__name__)


def to_jsonable(obj: Any) -> Any:
    """Recursively convert an object to JSON-serializable types.
    
    Handles:
    - numpy.bool_ → bool
    - numpy.int64 → int
    - numpy.float64 → float
    - pandas.NA / pandas.NaT → None
    - numpy.nan → None
    - numpy.ndarray → list
    - sets → lists
    - tuples → lists
    - dataclasses → dict
    - Unknown types → str(obj)
    
    Args:
        obj: Any Python object
    
    Returns:
        JSON-serializable version of the object
    """
    # Handle None
    if obj is None:
        return None
    
    # Handle numpy arrays first (before pd.isna check which fails on arrays)
    if isinstance(obj, np.ndarray):
        return [to_jsonable(item) for item in obj.tolist()]
    
    # Handle pandas NA/NaT (must check for scalar types only)
    try:
        if pd.isna(obj):
            return None
    except (ValueError, TypeError):
        # pd.isna fails on arrays and some other types
        pass
    
    # Handle numpy nan (for scalar floats)
    if isinstance(obj, float):
        try:
            if np.isnan(obj):
                return None
        except (ValueError, TypeError):
            pass
    
    # Handle numpy bool_
    if isinstance(obj, (np.bool_, )):
        return bool(obj)
    
    # Handle numpy integers
    if isinstance(obj, (np.integer, np.int64, np.int32, np.int16, np.int8)):
        return int(obj)
    
    # Handle numpy floats
    if isinstance(obj, (np.floating, np.float64, np.float32, np.float16)):
        return float(obj)
    
    # Handle booleans (must come before int check since bool is subclass of int)
    if isinstance(obj, bool):
        return obj
    
    # Handle basic types
    if isinstance(obj, (int, float, str)):
        return obj
    
    # Handle lists
    if isinstance(obj, list):
        return [to_jsonable(item) for item in obj]
    
    # Handle tuples (convert to list)
    if isinstance(obj, tuple):
        return [to_jsonable(item) for item in obj]
    
    # Handle sets (convert to sorted list for consistency)
    if isinstance(obj, set):
        return sorted([to_jsonable(item) for item in obj], key=lambda x: str(x))
    
    # Handle frozensets
    if isinstance(obj, frozenset):
        return sorted([to_jsonable(item) for item in obj], key=lambda x: str(x))
    
    # Handle dictionaries
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    
    # Handle dataclasses
    if is_dataclass(obj) and not isinstance(obj, type):
        return to_jsonable(asdict(obj))
    
    # Handle pandas Series
    if isinstance(obj, pd.Series):
        return to_jsonable(obj.to_dict())
    
    # Handle pandas DataFrame
    if isinstance(obj, pd.DataFrame):
        return to_jsonable(obj.to_dict('records'))
    
    # Handle bytes
    if isinstance(obj, bytes):
        try:
            return obj.decode('utf-8')
        except:
            return str(obj)
    
    # Fallback: convert to string
    try:
        return str(obj)
    except:
        return f"<non-serializable: {type(obj).__name__}>"


def safe_json_dumps(obj: Any, **kwargs) -> str:
    """Safely serialize object to JSON string.
    
    Args:
        obj: Object to serialize
        **kwargs: Additional arguments for json.dumps
    
    Returns:
        JSON string
    """
    return json.dumps(to_jsonable(obj), **kwargs)


def safe_json_dump(obj: Any, fp, **kwargs):
    """Safely serialize object to JSON file.
    
    Args:
        obj: Object to serialize
        fp: File-like object to write to
        **kwargs: Additional arguments for json.dump
    """
    json.dump(to_jsonable(obj), fp, **kwargs)
