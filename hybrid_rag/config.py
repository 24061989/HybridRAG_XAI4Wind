"""
Hybrid RAG — configuration & path constants.
All secrets come from PROJECT_ROOT/.env (same file used by run_evaluation.py).
Override any value by setting the corresponding environment variable.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# ── Paths ─────────────────────────────────────────────────────────────────────
HYBRID_RAG_DIR = Path(__file__).parent          # …/project_root/hybrid_rag/
PROJECT_ROOT   = HYBRID_RAG_DIR.parent          # …/project_root/
RESULTS_DIR    = HYBRID_RAG_DIR / "results"

# Input file lives in PROJECT_ROOT (never inside hybrid_rag/)
INPUT_FILE     = PROJECT_ROOT / "hybrid_rag_input_merged.csv"

# Enhanced discoveries (for enriched-gold evaluation)
ENHANCED_FILE  = PROJECT_ROOT / "discovery_validation" / "enhanced_validation" / "results" / "full_enhanced_results.csv"

# Load .env from project root — mirrors run_evaluation.py behaviour
# override=True ensures .env takes precedence over stale system env vars
load_dotenv(PROJECT_ROOT / ".env", override=True)

# ── LLM ───────────────────────────────────────────────────────────────────────
# Primary provider: openai
OPENAI_API_KEY  = os.environ.get("OPENAI_API_KEY", "")
OPENAI_MODEL    = os.environ.get("OPENAI_MODEL",    "gpt-4-turbo")
OPENAI_TEMP     = float(os.environ.get("OPENAI_TEMPERATURE", "0.0"))

# Optional provider: anthropic
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
ANTHROPIC_MODEL   = os.environ.get("ANTHROPIC_MODEL",   "claude-opus-4-5-20251101")
ANTHROPIC_TEMP    = float(os.environ.get("ANTHROPIC_TEMPERATURE", "0.0"))

# Which provider is active — default openai
LLM_PROVIDER = os.environ.get("LLM_PROVIDER", "openai").lower()


def get_active_api_key() -> str:
    return OPENAI_API_KEY if LLM_PROVIDER == "openai" else ANTHROPIC_API_KEY


def get_active_model() -> str:
    return OPENAI_MODEL if LLM_PROVIDER == "openai" else ANTHROPIC_MODEL


def get_active_temp() -> float:
    return OPENAI_TEMP if LLM_PROVIDER == "openai" else ANTHROPIC_TEMP


def validate_config() -> None:
    """Raise ValueError if the active provider has no API key."""
    key = get_active_api_key()
    if not key:
        var = "OPENAI_API_KEY" if LLM_PROVIDER == "openai" else "ANTHROPIC_API_KEY"
        raise ValueError(
            f"{var} is not set.  "
            f"Add it to {PROJECT_ROOT / '.env'} or export it in your shell."
        )


# ── Routing thresholds ────────────────────────────────────────────────────────
# VECTOR_FALLBACK: only accept HIGH-confidence unvalidated answers
FALLBACK_MIN_CONFIDENCE = os.environ.get("FALLBACK_MIN_CONFIDENCE", "HIGH")

# DISCOVERY: minimum citation quality to trust validated answer
DISCOVERY_MIN_CITATION  = os.environ.get("DISCOVERY_MIN_CITATION", "medium")

# COLLABORATIVE: prefer KG when its existing judge score meets this threshold
COLLAB_KG_MIN_SCORE     = int(os.environ.get("COLLAB_KG_MIN_SCORE", "3"))

# ── Evaluation ────────────────────────────────────────────────────────────────
ENABLE_LLM_JUDGE  = os.environ.get("ENABLE_LLM_JUDGE",  "true").lower()  == "true"
ENABLE_SEMANTIC   = os.environ.get("ENABLE_SEMANTIC",   "false").lower() == "true"
SAVE_INTERVAL     = int(os.environ.get("SAVE_INTERVAL", "25"))

# ── Abstention markers (same list checked by existing evaluator) ──────────────
ABSTAIN_MARKERS = [
    "[ABSTAIN",
    "ABSTAIN:",
    "INSUFFICIENT_CONTEXT",
    "No data found",
    "[No gold answer available]",
]
