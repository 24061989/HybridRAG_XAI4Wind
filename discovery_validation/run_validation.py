"""
Run full cross-reference validation on all 125 discovery cases.

Usage:
    python run_validation.py                          # OpenAI gpt-4o-mini (default)
    python run_validation.py --provider openai --model gpt-4o
    python run_validation.py --provider anthropic      # Claude Sonnet
    python run_validation.py --limit 10                # Test on first 10 cases
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from cross_reference_validator import (
    validate_all_discoveries,
    generate_high_quality_discoveries
)


def main():
    parser = argparse.ArgumentParser(description='Run discovery cross-reference validation')
    parser.add_argument('--limit', type=int, default=None,
                        help='Limit number of cases to validate (for testing)')
    parser.add_argument('--delay', type=float, default=1.0,
                        help='Delay between API calls in seconds (default: 1.0)')
    parser.add_argument('--input', type=str, default=None,
                        help='Input CSV path (default: auto-detect)')
    parser.add_argument('--provider', type=str, default='openai',
                        choices=['openai', 'anthropic'],
                        help='LLM provider (default: openai)')
    parser.add_argument('--model', type=str, default=None,
                        help='Model name (default: gpt-4o-mini for openai, claude-sonnet for anthropic)')
    parser.add_argument('--api-key', type=str, default=None,
                        help='API key (or set via env var)')
    args = parser.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)

    if args.input:
        input_csv = args.input
    else:
        candidates = [
            os.path.join(script_dir, 'discoveries_for_cross_ref_validation.csv'),
            os.path.join(project_root, 'results', 'DiscoveriesDataset',
                         'discoveries_for_cross_ref_validation.csv'),
        ]
        input_csv = None
        for path in candidates:
            if os.path.exists(path):
                input_csv = path
                break

        if not input_csv:
            print("ERROR: Could not find discoveries_for_cross_ref_validation.csv")
            print("Searched:")
            for p in candidates:
                print(f"  {p}")
            sys.exit(1)

    results_dir = os.path.join(script_dir, 'results')
    output_csv = os.path.join(results_dir, 'discovery_validation_results.csv')
    summary_json = os.path.join(results_dir, 'discovery_validation_summary.json')

    results_df = validate_all_discoveries(
        input_csv=input_csv,
        output_csv=output_csv,
        summary_json=summary_json,
        limit=args.limit,
        delay_between_calls=args.delay,
        provider=args.provider,
        model=args.model,
        api_key=args.api_key
    )

    high_quality_csv = os.path.join(results_dir, 'high_quality_discoveries.csv')
    generate_high_quality_discoveries(output_csv, high_quality_csv)

    print("\nValidation complete. Output files:")
    print(f"  Results:      {output_csv}")
    print(f"  Summary:      {summary_json}")
    print(f"  High-quality: {high_quality_csv}")


if __name__ == "__main__":
    main()
