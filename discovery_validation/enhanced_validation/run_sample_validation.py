"""
Run enhanced citation validation on 10 diverse sample discoveries.

Usage:
    python run_sample_validation.py                        # OpenAI gpt-4o-mini (default)
    python run_sample_validation.py --model gpt-4o         # Use GPT-4o
    python run_sample_validation.py --provider anthropic    # Use Claude
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from enhanced_validator import (
    EnhancedCitationValidator,
    EnhancedValidationResult,
    select_diverse_sample,
    generate_quality_report,
    make_go_no_go_decision,
)
from dataclasses import asdict
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description="Enhanced citation validation - 10 sample test")
    parser.add_argument("--provider", default="openai", choices=["openai", "anthropic"])
    parser.add_argument("--model", default=None, help="Model name override")
    parser.add_argument("--delay", type=float, default=1.5, help="Delay between API calls (s)")
    parser.add_argument("--n", type=int, default=10, help="Number of samples")
    args = parser.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(script_dir, "results")
    os.makedirs(results_dir, exist_ok=True)

    parent_results = os.path.join(os.path.dirname(script_dir), "results")
    hq_csv = os.path.join(parent_results, "high_quality_discoveries.csv")
    mq_csv = os.path.join(parent_results, "medium_quality_discoveries.csv")

    if not os.path.exists(hq_csv):
        print(f"ERROR: {hq_csv} not found. Run Day 5 validation first.")
        sys.exit(1)

    # Select diverse sample
    print("=" * 80)
    print("ENHANCED CITATION VALIDATION - SAMPLE TEST")
    print("=" * 80)

    sample = select_diverse_sample(hq_csv, mq_csv, n=args.n)
    print(f"\nSelected {len(sample)} diverse discoveries:")
    for _, row in sample.iterrows():
        q = row["question"][:80]
        print(f"  {row['row_id']}: {q}")

    # Initialise validator
    validator = EnhancedCitationValidator(
        provider=args.provider,
        model=args.model,
    )

    results_list = []
    evidence_chains = {}

    print(f"\nValidating with exact citations...\n")
    for idx, row in sample.iterrows():
        case_num = idx + 1
        print(f"[{case_num}/{len(sample)}] {row['row_id']}: {row['question'][:60]}...", flush=True)

        result = validator.validate_with_exact_citations(
            row_id=str(row["row_id"]),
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
            "validation_decision": result.validation_decision,
            "citation_quality": result.citation_quality,
            "public_source_count": result.public_source_count,
            "subscription_source_count": result.subscription_source_count,
            "total_citations": result.total_citations,
            "confidence_score": result.confidence_score,
            "reproducibility_instructions": result.reproducibility_instructions[:300],
        }
        results_list.append(result_dict)

        evidence_chains[result.row_id] = {
            "question": result.question,
            "answer": result.answer,
            "evidence_chain": [asdict(e) for e in result.evidence_chain],
            "internal_context": [asdict(c) for c in result.internal_context_support],
            "citation_quality": result.citation_quality,
            "public_source_count": result.public_source_count,
            "total_citations": result.total_citations,
            "reproducibility_instructions": result.reproducibility_instructions,
        }

        print(f"  -> {result.citation_quality.upper()} | "
              f"{result.total_citations} citations ({result.public_source_count} public)")

        if case_num < len(sample):
            time.sleep(args.delay)

    # Save results CSV
    csv_path = os.path.join(results_dir, "sample_10_enhanced_results.csv")
    pd.DataFrame(results_list).to_csv(csv_path, index=False)
    print(f"\nResults saved: {csv_path}")

    # Save evidence chains JSON
    json_path = os.path.join(results_dir, "sample_10_evidence_chains.json")
    with open(json_path, "w") as f:
        json.dump(evidence_chains, f, indent=2)
    print(f"Evidence chains saved: {json_path}")

    # Generate quality report
    report = generate_quality_report(results_list)
    report_path = os.path.join(results_dir, "citation_quality_report.txt")
    with open(report_path, "w") as f:
        f.write(report)
    print(f"Quality report saved: {report_path}")

    # Generate go/no-go decision
    decision = make_go_no_go_decision(results_list)
    decision_path = os.path.join(results_dir, "go_no_go_decision.txt")
    with open(decision_path, "w") as f:
        f.write(decision)
    print(f"Decision saved: {decision_path}")

    # Print results
    print()
    print(report)
    print()
    print(decision)


if __name__ == "__main__":
    main()
