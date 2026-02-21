"""
Run enhanced citation validation on ALL discoveries (high + medium quality).

Usage:
    python run_full_validation.py                          # All 111 discoveries
    python run_full_validation.py --limit 20               # First 20 only
    python run_full_validation.py --model gpt-4o           # Use GPT-4o
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from enhanced_validator import (
    EnhancedCitationValidator,
    generate_quality_report,
    make_go_no_go_decision,
)
from dataclasses import asdict
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description="Full enhanced citation validation")
    parser.add_argument("--provider", default="openai", choices=["openai", "anthropic"])
    parser.add_argument("--model", default=None)
    parser.add_argument("--delay", type=float, default=1.0)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(script_dir, "results")
    os.makedirs(results_dir, exist_ok=True)

    # Load combined input
    input_csv = os.path.join(script_dir, "all_discoveries_for_enhanced_validation.csv")
    if not os.path.exists(input_csv):
        print(f"ERROR: {input_csv} not found. Run the preparation step first.")
        sys.exit(1)

    discoveries = pd.read_csv(input_csv)
    if args.limit:
        discoveries = discoveries.head(args.limit)

    total = len(discoveries)
    print("=" * 80)
    print("ENHANCED CITATION VALIDATION - FULL RUN")
    print("=" * 80)
    print(f"\nTotal discoveries: {total}")
    print(f"  SUPPORTED:           {(discoveries['validation_decision'] == 'SUPPORTED').sum()}")
    print(f"  PARTIALLY_SUPPORTED: {(discoveries['validation_decision'] == 'PARTIALLY_SUPPORTED').sum()}")
    print(f"\nProvider: {args.provider}, Model: {args.model or 'default'}")
    print(f"Delay: {args.delay}s between calls")
    print()

    validator = EnhancedCitationValidator(
        provider=args.provider,
        model=args.model,
    )

    results_list = []
    evidence_chains = {}
    checkpoint_interval = 20

    output_csv = os.path.join(results_dir, "full_enhanced_results.csv")
    output_json = os.path.join(results_dir, "full_evidence_chains.json")
    checkpoint_csv = os.path.join(results_dir, "full_enhanced_results_checkpoint.csv")

    start_time = time.time()

    for idx, row in discoveries.iterrows():
        case_num = len(results_list) + 1
        rid = str(row["row_id"])
        q_short = str(row["question"])[:55]
        print(f"[{case_num}/{total}] {rid}: {q_short}...", end=" ", flush=True)

        result = validator.validate_with_exact_citations(
            row_id=rid,
            question=str(row["question"]),
            answer=str(row.get("vector_answer", row.get("vector_rag_answer", ""))),
            vector_chunks_json=str(row.get("vector_rag_chunks", "[]")),
            original_evidence=str(row.get("supporting_evidence", "")),
            original_sources=str(row.get("cross_reference_sources", "[]")),
        )

        result_dict = {
            "row_id": result.row_id,
            "question": result.question,
            "answer": result.answer[:200],
            "validation_decision": str(row.get("validation_decision", "")),
            "original_confidence": float(row.get("confidence_score", 0)),
            "citation_quality": result.citation_quality,
            "public_source_count": result.public_source_count,
            "subscription_source_count": result.subscription_source_count,
            "total_citations": result.total_citations,
            "enhanced_confidence": result.confidence_score,
            "reproducibility_instructions": result.reproducibility_instructions[:300],
        }
        results_list.append(result_dict)

        evidence_chains[result.row_id] = {
            "question": result.question,
            "answer": result.answer,
            "validation_decision": str(row.get("validation_decision", "")),
            "evidence_chain": [asdict(e) for e in result.evidence_chain],
            "internal_context": [asdict(c) for c in result.internal_context_support],
            "citation_quality": result.citation_quality,
            "public_source_count": result.public_source_count,
            "total_citations": result.total_citations,
            "reproducibility_instructions": result.reproducibility_instructions,
        }

        print(f"{result.citation_quality.upper():6s} | "
              f"{result.total_citations} cites ({result.public_source_count} pub)")

        # Checkpoint
        if case_num % checkpoint_interval == 0:
            pd.DataFrame(results_list).to_csv(checkpoint_csv, index=False)
            elapsed = time.time() - start_time
            rate = elapsed / case_num
            remaining = rate * (total - case_num)
            print(f"  [Checkpoint {case_num}/{total} | "
                  f"{elapsed:.0f}s elapsed | ~{remaining:.0f}s remaining]")

        if case_num < total:
            time.sleep(args.delay)

    elapsed_total = time.time() - start_time
    print(f"\nCompleted {total} validations in {elapsed_total:.0f}s "
          f"({elapsed_total/60:.1f} min)")

    # ---- Save final results ----
    results_df = pd.DataFrame(results_list)
    results_df.to_csv(output_csv, index=False)
    print(f"Results saved: {output_csv}")

    with open(output_json, "w") as f:
        json.dump(evidence_chains, f, indent=2)
    print(f"Evidence chains saved: {output_json}")

    # Remove checkpoint
    if os.path.exists(checkpoint_csv):
        os.remove(checkpoint_csv)

    # ---- Quality report ----
    report = generate_quality_report(results_list)
    report_path = os.path.join(results_dir, "full_citation_quality_report.txt")
    with open(report_path, "w") as f:
        f.write(report)
    print(f"Quality report saved: {report_path}")

    # ---- Go/no-go decision ----
    decision = make_go_no_go_decision(results_list)
    decision_path = os.path.join(results_dir, "full_go_no_go_decision.txt")
    with open(decision_path, "w") as f:
        f.write(decision)
    print(f"Decision saved: {decision_path}")

    # ---- Breakdown by validation_decision ----
    print("\n" + "=" * 80)
    print("BREAKDOWN BY ORIGINAL VALIDATION DECISION")
    print("=" * 80)
    for vd in ["SUPPORTED", "PARTIALLY_SUPPORTED"]:
        subset = [r for r in results_list if r.get("validation_decision") == vd]
        if not subset:
            continue
        n = len(subset)
        hi = sum(1 for r in subset if r["citation_quality"] == "high")
        md = sum(1 for r in subset if r["citation_quality"] == "medium")
        lo = sum(1 for r in subset if r["citation_quality"] == "low")
        avg_cites = sum(r["total_citations"] for r in subset) / n
        avg_pub = sum(r["public_source_count"] for r in subset) / n
        print(f"\n  {vd} (n={n}):")
        print(f"    High: {hi} ({hi/n*100:.1f}%)  Medium: {md} ({md/n*100:.1f}%)  Low: {lo} ({lo/n*100:.1f}%)")
        print(f"    Avg citations: {avg_cites:.1f}  Avg public: {avg_pub:.1f}")

    # ---- Breakdown by question type ----
    print("\n" + "=" * 80)
    print("BREAKDOWN BY QUESTION TYPE")
    print("=" * 80)

    def categorise(q):
        q = q.lower()
        if "unit" in q: return "SCADA_units"
        if "label" in q: return "SCADA_label"
        if "component" in q and "affect" in q: return "component_impact"
        if "inspection" in q or "predictive" in q: return "maintenance"
        if "corrective" in q: return "corrective"
        if "alarm" in q: return "alarm"
        if "fault" in q and ("type" in q or "caused" in q or "relate" in q): return "SCADA_fault"
        return "other"

    for r in results_list:
        r["_cat"] = categorise(r["question"])

    cats = {}
    for r in results_list:
        c = r["_cat"]
        if c not in cats:
            cats[c] = []
        cats[c].append(r)

    for cat_name, items in sorted(cats.items(), key=lambda x: -len(x[1])):
        n = len(items)
        hi = sum(1 for r in items if r["citation_quality"] == "high")
        md = sum(1 for r in items if r["citation_quality"] == "medium")
        lo = sum(1 for r in items if r["citation_quality"] == "low")
        avg_c = sum(r["total_citations"] for r in items) / n
        print(f"\n  {cat_name} (n={n}):")
        print(f"    High: {hi}  Medium: {md}  Low: {lo}  |  Avg cites: {avg_c:.1f}")

    # Print summaries
    print("\n")
    print(report)
    print()
    print(decision)


if __name__ == "__main__":
    main()
