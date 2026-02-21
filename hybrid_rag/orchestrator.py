"""
Hybrid RAG orchestrator — routes every row and saves results.
No LLM calls except for the rare COLLABORATIVE mode (<=4 rows).
Checkpointing follows the same temp-file-rename pattern as run_evaluation.py.
"""

import logging
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd
from tqdm import tqdm

# make project root importable (same as run_evaluation.py's sys.path trick)
_HERE = Path(__file__).parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent))

import config as cfg
from answer_selector import (
    select_kg_primary,
    select_discovery,
    select_vector_fallback,
    select_collaborative,
    select_abstain,
)

logger = logging.getLogger(__name__)

# Output column order matches the existing evaluated CSVs (results_full.csv)
_OUTPUT_COLS = [
    "row_id", "question", "gold_answer", "hybrid_mode",
    "hybrid_answer", "hybrid_source", "hybrid_confidence",
    "hybrid_caveat", "synthesis_used",
    "kg_context_used", "vec_context_used",
    "kg_answer", "vec_answer",
    "kg_judge_correctness", "vec_judge_correctness",
    "vector_confidence", "is_discovery",
    "validated_discovery", "citation_quality", "enhanced_confidence",
    "hybrid_timestamp",
]


def _init_llm_client():
    """Initialise LLM client — identical pattern to run_evaluation.py."""
    if cfg.LLM_PROVIDER == "openai":
        from openai import OpenAI
        return OpenAI(api_key=cfg.OPENAI_API_KEY)
    else:
        from anthropic import Anthropic
        return Anthropic(api_key=cfg.ANTHROPIC_API_KEY)


def _save(records: list, path: Path) -> None:
    """Atomic save via temp-file rename (mirrors _save_results in run_evaluation.py)."""
    tmp = path.with_suffix(".tmp")
    pd.DataFrame(records).to_csv(tmp, index=False)
    tmp.replace(path)


def load_input(max_rows: Optional[int] = None) -> pd.DataFrame:
    """Load hybrid_rag_input_merged.csv from project root."""
    if not cfg.INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found: {cfg.INPUT_FILE}\n"
            f"Expected location: {cfg.INPUT_FILE}\n"
            "Make sure hybrid_rag_input_merged.csv is in the project root."
        )
    df = pd.read_csv(cfg.INPUT_FILE)
    if max_rows:
        df = df.head(max_rows)
    logger.info(
        "Loaded %d rows from %s | modes: %s",
        len(df), cfg.INPUT_FILE.name, df["hybrid_mode"].value_counts().to_dict(),
    )
    return df


def route_row(row: pd.Series, llm_client) -> dict:
    """Dispatch one row to the correct selector."""
    mode = str(row.get("hybrid_mode", "ABSTAIN"))
    try:
        if   mode == "KG_PRIMARY":      return select_kg_primary(row)
        elif mode == "DISCOVERY":       return select_discovery(row)
        elif mode == "VECTOR_FALLBACK": return select_vector_fallback(row)
        elif mode == "COLLABORATIVE":   return select_collaborative(row, llm_client)
        else:                           return select_abstain(row)
    except Exception as exc:
        logger.error("[%s] routing error (mode=%s): %s", row.get("row_id", "?"), mode, exc)
        return select_abstain(row, reason=f"Routing error: {exc}")


def run_routing(
    max_rows:  Optional[int] = None,
    resume:    bool           = True,
    save_interval: int        = None,
) -> pd.DataFrame:
    """
    Run the full routing pass over all 1 000 rows.

    Args:
        max_rows:      Limit rows (None = all).
        resume:        Skip rows already in the output file (checkpoint).
        save_interval: Override config.SAVE_INTERVAL.

    Returns:
        DataFrame with hybrid answers + provenance columns.
    """
    cfg.validate_config()
    cfg.RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    interval    = save_interval or cfg.SAVE_INTERVAL
    output_path = cfg.RESULTS_DIR / "hybrid_rag_results.csv"
    llm_client  = _init_llm_client()

    df = load_input(max_rows)

    # ── Resume from checkpoint ────────────────────────────────────────────────
    records: list = []
    done_ids: set = set()

    if resume and output_path.exists():
        existing = pd.read_csv(output_path)
        done_ids = set(existing["row_id"].astype(str).tolist())
        records  = existing.to_dict("records")
        df       = df[~df["row_id"].astype(str).isin(done_ids)]
        logger.info("Resuming: %d done, %d remaining", len(done_ids), len(df))

    # ── Routing loop ──────────────────────────────────────────────────────────
    t0 = time.time()
    logger.info("Routing %d rows ...", len(df))

    for i, (_, row) in enumerate(tqdm(df.iterrows(), total=len(df), desc="Hybrid routing")):
        selection = route_row(row, llm_client)

        records.append({
            "row_id":               str(row["row_id"]),
            "question":             str(row["question"]),
            "gold_answer":          str(row["gold_answer"]),
            "hybrid_mode":          str(row["hybrid_mode"]),
            # ── Hybrid output ─────────────────────────────────────────────
            "hybrid_answer":        selection["hybrid_answer"],
            "hybrid_source":        selection["hybrid_source"],
            "hybrid_confidence":    selection["hybrid_confidence"],
            "hybrid_caveat":        selection.get("hybrid_caveat"),
            "synthesis_used":       bool(selection.get("synthesis_used", False)),
            "kg_context_used":      bool(selection["kg_context_used"]),
            "vec_context_used":     bool(selection["vec_context_used"]),
            # ── Originals for comparison ──────────────────────────────────
            "kg_answer":            str(row.get("generated_answer", "")),
            "vec_answer":           str(row.get("vector_rag_answer", "")),
            "kg_judge_correctness": int(row.get("kg_judge_correctness", 0)),
            "vec_judge_correctness":int(row.get("vec_judge_correctness", 0)),
            "vector_confidence":    str(row.get("vector_confidence", "")),
            "is_discovery":         bool(row.get("is_discovery", False)),
            "validated_discovery":  row.get("validated_discovery_answer"),
            "citation_quality":     row.get("citation_quality"),
            "enhanced_confidence":  row.get("enhanced_confidence"),
            "hybrid_timestamp":     datetime.now().isoformat(),
        })

        # Checkpoint
        if (i + 1) % interval == 0:
            _save(records, output_path)

    _save(records, output_path)
    logger.info("Routing done: %d rows in %.1fs -> %s", len(records), time.time()-t0, output_path)

    return pd.read_csv(output_path)
