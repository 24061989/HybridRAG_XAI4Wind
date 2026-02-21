#!/usr/bin/env python3
"""
Hybrid RAG Pipeline — main entry point.

Usage:
    # From project root:
    python hybrid_rag/run_hybrid.py                     # full run
    python hybrid_rag/run_hybrid.py --max-rows 20       # quick smoke-test
    python hybrid_rag/run_hybrid.py --skip-eval         # routing only (fast)
    python hybrid_rag/run_hybrid.py --provider anthropic
    python hybrid_rag/run_hybrid.py --no-resume         # fresh start
    python hybrid_rag/run_hybrid.py --enable-semantic   # add BERTScore

Expected runtime
    Routing only              :  < 1 minute   (no LLM calls)
    + LLM judge (1 000 rows)  :  45 - 90 min
    + semantic metrics        :  add 2 - 3 h

Output  (all in hybrid_rag/results/)
    hybrid_rag_results.csv         routing decisions + hybrid answers
    hybrid_rag_evaluated.csv       + judge / overlap / semantic scores
    hybrid_rag_summary.json        aggregate metrics
    hybrid_rag_mode_breakdown.csv  per-mode performance table
"""

import argparse
import json
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd

# ── Path bootstrap (same as run_evaluation.py) ────────────────────────────────
_HERE        = Path(__file__).parent                   # hybrid_rag/
PROJECT_ROOT = _HERE.parent                            # project root
sys.path.insert(0, str(_HERE))                         # hybrid_rag/ modules
sys.path.insert(0, str(PROJECT_ROOT))                  # evaluator.py + run_evaluation.py

# ── Load .env before anything else (mirrors run_evaluation.py main()) ─────────
try:
    from dotenv import load_dotenv
    load_dotenv(PROJECT_ROOT / ".env", override=True)
except ImportError:
    pass  # dotenv optional; keys may already be in env


# ─────────────────────────────────────────────────────────────────────────────
def setup_logging(log_level: str = "INFO") -> logging.Logger:
    """Configure logging — identical signature to run_evaluation.py."""
    import config as cfg

    cfg.RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level   = getattr(logging, log_level.upper()),
        format  = "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt = "%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(cfg.RESULTS_DIR / "hybrid_rag.log"),
        ],
        force=True,
    )
    return logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
def _print_banner(provider: str, model: str, max_rows: Optional[int]) -> None:
    print("\n" + "=" * 70)
    print("  HYBRID RAG PIPELINE  —  XAI4Wind")
    print("=" * 70)
    print(f"  Provider   : {provider.upper()}")
    print(f"  Model      : {model}")
    print(f"  Input      : hybrid_rag_input_merged.csv  (project root)")
    print(f"  Max rows   : {max_rows or 'ALL  (1 000)'}")
    print(f"  Output     : hybrid_rag/results/")
    print("=" * 70 + "\n")


# ─────────────────────────────────────────────────────────────────────────────
def _run_evaluation(
    results_df:        pd.DataFrame,
    enable_llm_judge:  bool,
    enable_semantic:   bool,
    save_interval:     int,
    resume:            bool,
) -> pd.DataFrame:
    """
    Evaluate hybrid answers using the existing ResultsEvaluator from
    run_evaluation.py — no code duplication.

    We write a temporary CSV so we can call run_evaluation() which
    accepts file paths, exactly as the existing CLI does.
    """
    import config as cfg
    from run_evaluation import run_evaluation  # reuse the project's evaluator

    tmp_input  = cfg.RESULTS_DIR / "_hybrid_tmp_for_eval.csv"
    output_csv = cfg.RESULTS_DIR / "hybrid_rag_evaluated.csv"

    # run_evaluation expects 'gold_answer' and 'vector_rag_answer' columns.
    # We map hybrid columns to those names for compatibility.
    eval_df = results_df.copy()
    eval_df["vector_rag_answer"] = eval_df["hybrid_answer"]   # what gets judged
    eval_df["vector_rag_chunks"] = None                        # no chunk re-scoring
    eval_df.to_csv(tmp_input, index=False)

    run_evaluation(
        results_file            = str(tmp_input),
        gold_answers_file       = str(tmp_input),   # gold_answer col already present
        output_file             = str(output_csv),
        id_column               = "row_id",
        question_column         = "question",
        generated_answer_column = "hybrid_answer",
        gold_answer_column      = "gold_answer",
        chunks_column           = "vector_rag_chunks",
        enable_llm_judge        = enable_llm_judge,
        enable_semantic         = enable_semantic,
        save_interval           = save_interval,
        resume                  = resume,
    )

    tmp_input.unlink(missing_ok=True)

    return pd.read_csv(output_csv)


# ─────────────────────────────────────────────────────────────────────────────
def _build_summary(
    results_df:   pd.DataFrame,
    evaluated_df: Optional[pd.DataFrame],
) -> dict:
    """Build aggregate summary — same structure as run_evaluation summary JSONs."""
    total      = len(results_df)
    non_abstain = results_df[
        ~results_df["hybrid_answer"].str.contains("ABSTAIN", na=False)
    ]

    summary = {
        "run_timestamp":   datetime.now().isoformat(),
        "total_queries":   total,
        "coverage_pct":    round(len(non_abstain) / total * 100, 2),
        "baselines": {
            "kg_correctness":     4.82,
            "vector_correctness": 3.51,
            "kg_coverage_pct":    79.4,
        },
        "mode_distribution": {
            mode: {"count": int(cnt), "pct": round(cnt / total * 100, 1)}
            for mode, cnt in results_df["hybrid_mode"].value_counts().items()
        },
        "source_attribution": {
            "kg_only":        int((results_df["kg_context_used"]  & ~results_df["vec_context_used"]).sum()),
            "vector_only":    int((~results_df["kg_context_used"] &  results_df["vec_context_used"]).sum()),
            "both":           int((results_df["kg_context_used"]  &  results_df["vec_context_used"]).sum()),
            "abstained":      int((results_df["hybrid_mode"] == "ABSTAIN").sum()),
        },
        "llm_judge_scores": {},
        "overlap_metrics":  {},
        "semantic_metrics": {},
    }

    if evaluated_df is not None:
        for col, section in [
            ("judge_correctness",       "llm_judge_scores"),
            ("judge_faithfulness",      "llm_judge_scores"),
            ("judge_relevance",         "llm_judge_scores"),
            ("judge_context_precision", "llm_judge_scores"),
            ("bleu",                    "overlap_metrics"),
            ("rouge1_f1",               "overlap_metrics"),
            ("rouge2_f1",               "overlap_metrics"),
            ("rougeL_f1",               "overlap_metrics"),
            ("bertscore_f1",            "semantic_metrics"),
            ("sentence_similarity",     "semantic_metrics"),
        ]:
            if col in evaluated_df.columns:
                vals = pd.to_numeric(evaluated_df[col], errors="coerce").dropna()
                if len(vals):
                    summary[section][col] = {
                        "mean": round(float(vals.mean()), 3),
                        "std":  round(float(vals.std()),  3),
                        "min":  round(float(vals.min()),  3),
                        "max":  round(float(vals.max()),  3),
                    }

    return summary


def _build_mode_breakdown(
    results_df:   pd.DataFrame,
    evaluated_df: Optional[pd.DataFrame],
) -> pd.DataFrame:
    """Per-mode performance table — ready to paste into the paper."""
    base = (
        results_df.groupby("hybrid_mode")
        .agg(count=("row_id", "count"))
        .reset_index()
    )
    base["pct"] = (base["count"] / len(results_df) * 100).round(1)

    if evaluated_df is not None and "judge_correctness" in evaluated_df.columns:
        scores = (
            evaluated_df.groupby("hybrid_mode")["judge_correctness"]
            .mean()
            .round(3)
            .reset_index()
            .rename(columns={"judge_correctness": "avg_judge_correctness"})
        )
        base = base.merge(scores, on="hybrid_mode", how="left")

    return base


# ─────────────────────────────────────────────────────────────────────────────
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Hybrid RAG Pipeline — XAI4Wind",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--max-rows",        type=int,  default=None,
                        help="Limit rows for quick tests (default: all 1 000)")
    parser.add_argument("--provider",        type=str,  default=None,
                        choices=["openai", "anthropic"],
                        help="Override LLM_PROVIDER in .env")
    parser.add_argument("--skip-eval",       action="store_true",
                        help="Routing only — skip LLM judge and metrics")
    parser.add_argument("--no-resume",       action="store_true",
                        help="Ignore checkpoints and start fresh")
    parser.add_argument("--enable-semantic", action="store_true",
                        help="Enable BERTScore + sentence similarity (slow)")
    parser.add_argument("--save-interval",   type=int,  default=None,
                        help="Checkpoint every N rows (default from config)")
    parser.add_argument("--log-level",       type=str,  default="INFO",
                        choices=["DEBUG", "INFO", "WARNING"])

    args = parser.parse_args()

    # ── Apply CLI overrides to env before importing config ────────────────────
    if args.provider:
        os.environ["LLM_PROVIDER"] = args.provider
    if args.skip_eval:
        os.environ["ENABLE_LLM_JUDGE"] = "false"
    if args.enable_semantic:
        os.environ["ENABLE_SEMANTIC"] = "true"

    import config as cfg

    logger = setup_logging(args.log_level)
    _print_banner(cfg.LLM_PROVIDER, cfg.get_active_model(), args.max_rows)

    # ── Step 1 — Routing (no LLM except COLLABORATIVE) ────────────────────────
    from orchestrator import run_routing

    logger.info("Step 1/3: Answer-selection routing ...")
    results_df = run_routing(
        max_rows      = args.max_rows,
        resume        = not args.no_resume,
        save_interval = args.save_interval,
    )

    mode_counts = results_df["hybrid_mode"].value_counts()
    print("\nROUTING COMPLETE")
    print("-" * 40)
    for mode, cnt in mode_counts.items():
        print(f"  {mode:<22}  {cnt:>4}  ({cnt/len(results_df)*100:5.1f} %)")

    coverage = (~results_df["hybrid_answer"].str.contains("ABSTAIN", na=False)).mean() * 100
    print(f"\n  Coverage  : {coverage:.1f} %   (KG-only baseline: 79.4 %)")

    # ── Step 2 — Evaluation ───────────────────────────────────────────────────
    evaluated_df: Optional[pd.DataFrame] = None

    if cfg.ENABLE_LLM_JUDGE and not args.skip_eval:
        logger.info("Step 2/3: LLM-judge evaluation (may take 45 - 90 min) ...")
        print("\nRunning evaluation ...")
        t0 = time.time()

        evaluated_df = _run_evaluation(
            results_df       = results_df,
            enable_llm_judge = cfg.ENABLE_LLM_JUDGE,
            enable_semantic  = cfg.ENABLE_SEMANTIC,
            save_interval    = args.save_interval or cfg.SAVE_INTERVAL,
            resume           = not args.no_resume,
        )

        elapsed = time.time() - t0
        print(f"\nEvaluation done in {elapsed/60:.1f} min")

        print("\nEVALUATION SCORES")
        print("-" * 40)
        for col in ["judge_correctness", "judge_faithfulness",
                    "judge_relevance", "judge_context_precision"]:
            if col in evaluated_df.columns:
                mean = pd.to_numeric(evaluated_df[col], errors="coerce").mean()
                print(f"  {col:<30}  {mean:.3f} / 5")
    else:
        logger.info("Step 2/3: Evaluation skipped")
        evaluated_df = results_df.copy()

    # ── Step 3 — Summary & reports ────────────────────────────────────────────
    logger.info("Step 3/3: Writing summary ...")

    summary        = _build_summary(results_df, evaluated_df)
    mode_breakdown = _build_mode_breakdown(results_df, evaluated_df)

    summary_path    = cfg.RESULTS_DIR / "hybrid_rag_summary.json"
    breakdown_path  = cfg.RESULTS_DIR / "hybrid_rag_mode_breakdown.csv"

    with open(summary_path, "w") as fh:
        json.dump(summary, fh, indent=2)
    mode_breakdown.to_csv(breakdown_path, index=False)

    # ── Final banner ──────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("  HYBRID RAG PIPELINE COMPLETE")
    print("=" * 70)
    print(f"  Results      : {cfg.RESULTS_DIR / 'hybrid_rag_results.csv'}")
    if not args.skip_eval and cfg.ENABLE_LLM_JUDGE:
        print(f"  Evaluated    : {cfg.RESULTS_DIR / 'hybrid_rag_evaluated.csv'}")
    print(f"  Summary      : {summary_path}")
    print(f"  Mode table   : {breakdown_path}")
    print(f"  Coverage     : {summary['coverage_pct']} %")
    if summary["llm_judge_scores"].get("judge_correctness"):
        mean_c = summary["llm_judge_scores"]["judge_correctness"]["mean"]
        print(f"  Correctness  : {mean_c} / 5   (KG: 4.82  |  Vector: 3.51)")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
