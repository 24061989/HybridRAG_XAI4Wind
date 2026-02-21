"""
Per-mode answer selection — zero LLM calls.

Each select_* function accepts a pandas Series (one merged row) and returns:
{
    hybrid_answer:      str   — the chosen answer text
    hybrid_source:      str   — human-readable provenance
    hybrid_mode:        str   — echoes the input mode
    hybrid_confidence:  str   — "high" | "medium" | "low" | "N/A"
    kg_context_used:    bool
    vec_context_used:   bool
    synthesis_used:     bool
    hybrid_caveat:      str | None
}
"""

import logging
from typing import Dict, Any, Optional

import pandas as pd

import config as cfg

logger = logging.getLogger(__name__)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _is_abstention(text: Any) -> bool:
    """Return True if text is null or contains any abstention marker."""
    if pd.isna(text) or not str(text).strip():
        return True
    upper = str(text).upper()
    return any(m.upper() in upper for m in cfg.ABSTAIN_MARKERS)


def _quality_rank(label: Any) -> int:
    """Map citation quality label to sortable integer (higher = better)."""
    return {"high": 3, "medium": 2, "low": 1}.get(str(label).lower(), 0)


# ── Selectors ─────────────────────────────────────────────────────────────────

def select_kg_primary(row: pd.Series) -> Dict[str, Any]:
    """
    KG_PRIMARY — KG answered and did not abstain.
    Return the existing KG answer unchanged; no new inference needed.
    Baseline correctness: 4.74 / 5.
    """
    return {
        "hybrid_answer":     str(row["generated_answer"]),
        "hybrid_source":     "KG-RAG",
        "hybrid_mode":       "KG_PRIMARY",
        "hybrid_confidence": "high",
        "kg_context_used":   True,
        "vec_context_used":  False,
        "synthesis_used":    False,
        "hybrid_caveat":     None,
    }


def select_discovery(row: pd.Series) -> Dict[str, Any]:
    """
    DISCOVERY — KG abstained but a cross-reference-validated Vector answer exists.
    Only used when citation quality >= DISCOVERY_MIN_CITATION threshold.
    Falls back to select_abstain if threshold not met or answer is null.
    """
    validated  = row.get("validated_discovery_answer")
    cit_qual   = row.get("citation_quality", "low")
    confidence = row.get("enhanced_confidence", 0.0)
    decision   = row.get("validation_decision", "SUPPORTED")

    # Quality guard
    if _quality_rank(cit_qual) < _quality_rank(cfg.DISCOVERY_MIN_CITATION):
        logger.debug(
            "[%s] DISCOVERY below citation threshold (%s < %s) -> ABSTAIN",
            row["row_id"], cit_qual, cfg.DISCOVERY_MIN_CITATION,
        )
        return select_abstain(row, reason="Discovery below citation-quality threshold")

    if _is_abstention(validated):
        return select_abstain(row, reason="Validated discovery answer is empty")

    conf_str = f"{float(confidence):.0f}/100" if not pd.isna(confidence) else "unknown"
    caveat = (
        f"Sourced from maintenance-manual corpus "
        f"(cross-reference validated — {decision}, "
        f"citation quality: {cit_qual}, confidence: {conf_str}). "
        "Verify against official documentation before safety-critical use."
    )

    return {
        "hybrid_answer":     str(validated),
        "hybrid_source":     "Vector-RAG (cross-reference validated)",
        "hybrid_mode":       "DISCOVERY",
        "hybrid_confidence": conf_str,
        "kg_context_used":   False,
        "vec_context_used":  True,
        "synthesis_used":    False,
        "hybrid_caveat":     caveat,
    }


def select_vector_fallback(row: pd.Series) -> Dict[str, Any]:
    """
    VECTOR_FALLBACK — KG abstained; Vector has an answer that was NOT in the
    validated discovery set.
    Only used when vector_confidence == FALLBACK_MIN_CONFIDENCE (default HIGH).
    Attaches an explicit unvalidated caveat.
    """
    vec_answer  = row.get("vector_rag_answer", "")
    vec_conf    = str(row.get("vector_confidence", "LOW")).upper()
    min_conf    = cfg.FALLBACK_MIN_CONFIDENCE.upper()

    if vec_conf != min_conf:
        logger.debug(
            "[%s] VECTOR_FALLBACK skipped (confidence %s, need %s) -> ABSTAIN",
            row["row_id"], vec_conf, min_conf,
        )
        return select_abstain(row, reason=f"Vector confidence {vec_conf} < required {min_conf}")

    if _is_abstention(vec_answer):
        return select_abstain(row, reason="Vector fallback answer is abstention")

    caveat = (
        "Retrieved from maintenance-manual corpus (NOT cross-reference validated). "
        "Treat as indicative guidance only — verify against official documentation."
    )

    return {
        "hybrid_answer":     str(vec_answer),
        "hybrid_source":     "Vector-RAG (unvalidated fallback)",
        "hybrid_mode":       "VECTOR_FALLBACK",
        "hybrid_confidence": "medium",
        "kg_context_used":   False,
        "vec_context_used":  True,
        "synthesis_used":    False,
        "hybrid_caveat":     caveat,
    }


def select_collaborative(row: pd.Series, llm_client: Optional[Any] = None) -> Dict[str, Any]:
    """
    COLLABORATIVE — both KG and Vector answered the same question (only 4 rows).

    Strategy:
    - If KG score >= COLLAB_KG_MIN_SCORE OR no llm_client -> prefer KG answer.
    - Otherwise call synthesizer to fuse both answers.
    """
    from synthesizer import synthesize  # local import avoids circular dependency

    kg_answer  = str(row.get("generated_answer", ""))
    kg_score   = int(row.get("kg_judge_correctness", 0))

    # Prefer KG if already high quality or no client available
    if kg_score >= cfg.COLLAB_KG_MIN_SCORE or llm_client is None:
        logger.debug("[%s] COLLABORATIVE: using KG answer (score=%d)", row["row_id"], kg_score)
        result = select_kg_primary(row)
        result["hybrid_mode"]      = "COLLABORATIVE"
        result["hybrid_source"]    = "KG-RAG (collaborative — KG preferred)"
        result["vec_context_used"] = True   # Vector was considered
        return result

    # LLM synthesis (rare — only when KG score is low)
    synthesized = synthesize(
        question    = str(row["question"]),
        kg_answer   = kg_answer[:600],
        kg_context  = str(row.get("generated_snippets", ""))[:400],
        vec_answer  = str(row.get("vector_rag_answer", ""))[:600],
        vec_context = str(row.get("vector_rag_chunks",  ""))[:400],
        llm_client  = llm_client,
    )

    return {
        "hybrid_answer":     synthesized,
        "hybrid_source":     "Hybrid (KG + Vector synthesized)",
        "hybrid_mode":       "COLLABORATIVE",
        "hybrid_confidence": "high",
        "kg_context_used":   True,
        "vec_context_used":  True,
        "synthesis_used":    True,
        "hybrid_caveat":     "Synthesized from KG and manual corpus — verify critical details.",
    }


def select_abstain(row: pd.Series, reason: str = "") -> Dict[str, Any]:
    """
    ABSTAIN — neither source can reliably answer.
    Mirrors the KG '[ABSTAIN: INSUFFICIENT_CONTEXT]' convention used throughout
    the existing evaluation files.
    """
    return {
        "hybrid_answer":     "[ABSTAIN: Insufficient information in available knowledge sources]",
        "hybrid_source":     "none",
        "hybrid_mode":       "ABSTAIN",
        "hybrid_confidence": "N/A",
        "kg_context_used":   False,
        "vec_context_used":  False,
        "synthesis_used":    False,
        "hybrid_caveat":     reason or None,
    }
