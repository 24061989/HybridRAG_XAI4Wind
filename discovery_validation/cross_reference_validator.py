"""
Cross-Reference Validator for Discovery Cases

Validates Vector-RAG discovery answers against authoritative wind turbine
maintenance knowledge. Uses LLM-as-judge with domain-specific prompts to
classify each discovery as SUPPORTED, PARTIALLY_SUPPORTED, UNSUPPORTED,
or UNABLE_TO_VERIFY.

Supports both Anthropic (Claude) and OpenAI (GPT) as LLM providers.
"""

import pandas as pd
import json
import re
import time
import os
from pathlib import Path
from typing import Dict, List, Any, Optional
from dataclasses import dataclass

# Load .env from project root if available
try:
    from dotenv import load_dotenv
    project_root = Path(__file__).resolve().parent.parent
    env_path = project_root / '.env'
    if env_path.exists():
        load_dotenv(env_path, override=True)
except ImportError:
    pass


@dataclass
class ValidationResult:
    """Result of cross-reference validation."""
    row_id: str
    validation_decision: str       # SUPPORTED, PARTIALLY_SUPPORTED, UNSUPPORTED, UNABLE_TO_VERIFY
    confidence_score: float        # 0-100
    supporting_evidence: str
    contradictions: str
    cross_reference_sources: List[str]
    procedural_safety_check: str   # PASS, FAIL, N/A
    recommended_action: str        # ACCEPT, ACCEPT_WITH_CAVEAT, REJECT
    reasoning: str


class CrossReferenceValidator:
    """
    Validates discovery answers via cross-reference to authoritative sources.

    Uses LLM with domain knowledge to assess whether Vector-RAG answers
    align with established wind turbine maintenance practices.

    Supports providers: 'openai' (default) or 'anthropic'.
    """

    def __init__(self,
                 provider: str = "openai",
                 model: Optional[str] = None,
                 temperature: float = 0.0,
                 max_retries: int = 3,
                 retry_delay: float = 5.0,
                 api_key: Optional[str] = None):
        self.provider = provider.lower()
        self.temperature = temperature
        self.max_retries = max_retries
        self.retry_delay = retry_delay

        if self.provider == "openai":
            import openai
            self.model = model or "gpt-4o-mini"
            api_key = api_key or os.environ.get("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("OPENAI_API_KEY not found.")
            self.client = openai.OpenAI(api_key=api_key)
        elif self.provider == "anthropic":
            import anthropic
            self.model = model or "claude-sonnet-4-20250514"
            api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
            if not api_key:
                raise ValueError("ANTHROPIC_API_KEY not found.")
            self.client = anthropic.Anthropic(api_key=api_key)
        else:
            raise ValueError(f"Unknown provider: {provider}. Use 'openai' or 'anthropic'.")

        print(f"Validator initialized: provider={self.provider}, model={self.model}")

    def _call_llm(self, prompt: str) -> str:
        """Call the LLM and return raw text response."""
        if self.provider == "openai":
            response = self.client.chat.completions.create(
                model=self.model,
                temperature=self.temperature,
                max_tokens=2000,
                messages=[
                    {"role": "system", "content": "You are an expert wind turbine maintenance engineer. Respond only in valid JSON."},
                    {"role": "user", "content": prompt}
                ]
            )
            return response.choices[0].message.content
        else:  # anthropic
            response = self.client.messages.create(
                model=self.model,
                max_tokens=2000,
                temperature=self.temperature,
                messages=[{"role": "user", "content": prompt}]
            )
            return response.content[0].text

    def validate_discovery(self,
                           question: str,
                           vector_answer: str,
                           vector_chunks: Any,
                           vector_confidence: str,
                           judge_relevance: float,
                           judge_faithfulness: float = 0) -> ValidationResult:
        """
        Cross-reference validate a single discovery case.
        """
        prompt = self._build_validation_prompt(
            question=question,
            answer=vector_answer,
            chunks=vector_chunks,
            confidence=vector_confidence,
            relevance=judge_relevance,
            faithfulness=judge_faithfulness
        )

        for attempt in range(self.max_retries):
            try:
                response_text = self._call_llm(prompt)
                result_json = self._parse_validation_response(response_text)

                return ValidationResult(
                    row_id="",  # Set by caller
                    validation_decision=result_json.get('validation_decision', 'UNABLE_TO_VERIFY'),
                    confidence_score=float(result_json.get('confidence_score', 0)),
                    supporting_evidence=result_json.get('supporting_evidence', ''),
                    contradictions=result_json.get('contradictions', '') or '',
                    cross_reference_sources=result_json.get('cross_reference_sources', []),
                    procedural_safety_check=result_json.get('procedural_safety_check', 'N/A'),
                    recommended_action=result_json.get('recommended_action', 'REJECT'),
                    reasoning=result_json.get('reasoning', '')
                )

            except Exception as e:
                err_str = str(e).lower()
                if 'rate' in err_str and 'limit' in err_str:
                    wait = self.retry_delay * (2 ** attempt)
                    print(f"    Rate limited, waiting {wait}s...")
                    time.sleep(wait)
                elif attempt < self.max_retries - 1:
                    time.sleep(self.retry_delay)
                    continue
                else:
                    return ValidationResult(
                        row_id="",
                        validation_decision='UNABLE_TO_VERIFY',
                        confidence_score=0,
                        supporting_evidence='',
                        contradictions=f"Validation error: {str(e)}",
                        cross_reference_sources=[],
                        procedural_safety_check='N/A',
                        recommended_action='REJECT',
                        reasoning=f"Error during validation: {str(e)}"
                    )

        return ValidationResult(
            row_id="",
            validation_decision='UNABLE_TO_VERIFY',
            confidence_score=0,
            supporting_evidence='',
            contradictions='Exhausted all retries',
            cross_reference_sources=[],
            procedural_safety_check='N/A',
            recommended_action='REJECT',
            reasoning='Failed after maximum retries'
        )

    def _build_validation_prompt(self,
                                 question: str,
                                 answer: str,
                                 chunks: Any,
                                 confidence: str,
                                 relevance: float,
                                 faithfulness: float) -> str:
        """Build cross-reference validation prompt with domain knowledge."""
        chunks_text = self._format_chunks(chunks)

        return f"""You are an expert wind turbine maintenance engineer validating an AI-generated answer against authoritative technical knowledge.

**CONTEXT:**
This is a "discovery case" where:
- A human annotator said "insufficient information" (couldn't answer from the Knowledge Graph)
- The Knowledge Graph returned null or empty for this query
- Vector-RAG found an answer by searching unstructured maintenance manuals
- **Your job**: Determine if the Vector-RAG answer is factually correct

**QUESTION:** {question}

**AI-GENERATED ANSWER (Vector-RAG):**
{answer}

**SYSTEM METADATA:**
- Vector-RAG Confidence: {confidence}
- Judge Relevance Score: {relevance}/5
- Judge Faithfulness Score: {faithfulness}/5

**RETRIEVED CONTEXT (Sources the AI Used):**
{chunks_text}

---

**VALIDATION CRITERIA:**

1. **FACTUAL ALIGNMENT**: Are the claims consistent with established wind turbine engineering (IEC 61400 series, SCADA specifications, OEM practices)?

2. **PROCEDURAL CORRECTNESS**: If describing maintenance procedures, do they align with industry best practices (GWO standards, manufacturer guidelines)?

3. **TERMINOLOGY ACCURACY**: Are technical terms (component names, SCADA features, alarm codes, units) used correctly?

4. **SAFETY COMPLIANCE**: Do recommended actions comply with safety standards? No dangerous or prohibited procedures?

5. **GROUNDEDNESS**: Is the answer supported by the retrieved context chunks, or is it extrapolating unsupported claims?

**AUTHORITATIVE REFERENCE KNOWLEDGE:**

**Wind Turbine Subsystems:**
- Rotor & Blades, Drive Train (gearbox, shafts), Generator, Power Electronics (converter, transformer)
- Yaw System, Pitch System, Brake System, Tower & Foundation
- Ground Line & Lightning Protection, Power Cabinet, Electrical Cabinets, Nacelle

**SCADA Feature Units (Standard):**
- Temperature: degrees Celsius (C)
- Speed (wind): meters per second (m/s)
- Speed (rotational): revolutions per minute (rpm)
- Power (active): kilowatts (kW)
- Power (reactive): kilovolt-amperes reactive (kVAr)
- Voltage: volts (V)
- Direction/Angle: degrees
- Frequency: hertz (Hz)

**Common SCADA Feature Labels:**
- Wind speed: WindSpeed1_Mean/Min/Max/Stdev, WindSpeed2_*, WindSpeed_mps_*
- Temperature: temp_1_*, temp_2_* (outdoor), GenBearing*Temp_*, GbxBearing*Temp_*
- Generator: GenStatortemp*, GenConverterSpeed_rpm_*
- Power: ActivePower_kW_*, ReactivePower_kVAr_*
- Voltage: GridVoltage_V_*
- Pitch: PitchAngle*_Mean/Min/Max/Stdev
- Yaw: YawAngle*, NacelleDirection*

**Common Maintenance Activities:**
- Corrective: Repair/replace failed components, troubleshoot alarms
- Preventive: Scheduled inspections, lubrication, bolt torque checks, visual inspections
- Predictive: Vibration analysis, oil analysis, thermography, SCADA trend monitoring
- Inspection: Visual checks, measurements, condition assessments

**Safety Standards:**
- Always follow lockout/tagout before maintenance
- Use appropriate PPE
- Document all maintenance activities
- Follow manufacturer specifications

---

**CLASSIFICATION RULES:**

**SUPPORTED** (80-100% confidence):
- All major claims verifiable against wind turbine maintenance knowledge
- Technical specifications (units, labels, values) are correct
- Procedures match documented practices
- No contradictions with authoritative sources

**PARTIALLY_SUPPORTED** (50-79% confidence):
- Core claims correct but some details unverified or generic
- General guidance is sound but lacks specifics
- Procedures plausible but not explicitly documented
- Answer is helpful despite gaps

**UNSUPPORTED** (<50% confidence):
- Major claims contradict known documentation
- Technical specifications are wrong (e.g., wrong units, wrong labels)
- Procedures violate safety standards
- Significant fabrication or factual errors

**UNABLE_TO_VERIFY**:
- Claims require turbine-model-specific documentation
- Answer makes claims that need proprietary OEM data
- Insufficient general knowledge to assess accuracy

---

**RESPOND IN VALID JSON ONLY (no other text):**

{{
  "validation_decision": "SUPPORTED" | "PARTIALLY_SUPPORTED" | "UNSUPPORTED" | "UNABLE_TO_VERIFY",
  "confidence_score": <number 0-100>,
  "supporting_evidence": "<specific facts/practices that corroborate the answer>",
  "contradictions": "<conflicts with known documentation, or null if none>",
  "cross_reference_sources": ["<relevant standard or practice>", ...],
  "procedural_safety_check": "PASS" | "FAIL" | "N/A",
  "recommended_action": "ACCEPT" | "ACCEPT_WITH_CAVEAT" | "REJECT",
  "reasoning": "<2-3 sentence explanation of validation decision>"
}}
"""

    def _format_chunks(self, chunks: Any) -> str:
        """Format retrieved chunks for prompt."""
        if chunks is None or (isinstance(chunks, float) and pd.isna(chunks)):
            return "No context chunks available"

        if isinstance(chunks, str):
            try:
                chunks = json.loads(chunks)
            except (json.JSONDecodeError, ValueError):
                return f"Raw context: {chunks[:500]}"

        if not isinstance(chunks, list):
            return "Invalid chunks format"

        if len(chunks) == 0:
            return "No context chunks available"

        formatted = []
        for i, chunk in enumerate(chunks[:5], 1):
            if isinstance(chunk, dict):
                chunk_id = chunk.get('chunk_id', 'unknown')
                source = chunk.get('source', 'Unknown')
                section = chunk.get('section', 'Unknown')
                similarity = chunk.get('similarity', 'N/A')
                text = chunk.get('text', chunk.get('document', ''))

                header = f"[Chunk {i}] ID: {chunk_id} | Source: {source} | Section: {section} | Similarity: {similarity}"
                if text:
                    formatted.append(f"{header}\n{text[:400]}")
                else:
                    formatted.append(header)
            else:
                formatted.append(f"[Chunk {i}] {str(chunk)[:400]}")

        return "\n\n".join(formatted) if formatted else "No parseable chunks"

    def _parse_validation_response(self, response_text: str) -> Dict[str, Any]:
        """Parse JSON validation response with robust error handling."""
        text = response_text.strip()

        # Remove markdown code blocks if present
        if '```' in text:
            match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', text, re.DOTALL)
            if match:
                text = match.group(1)

        # Find JSON object
        start = text.find('{')
        end = text.rfind('}') + 1

        if start >= 0 and end > start:
            json_str = text[start:end]
            result = json.loads(json_str)

            # Validate required fields
            valid_decisions = {'SUPPORTED', 'PARTIALLY_SUPPORTED', 'UNSUPPORTED', 'UNABLE_TO_VERIFY'}
            if result.get('validation_decision') not in valid_decisions:
                result['validation_decision'] = 'UNABLE_TO_VERIFY'

            valid_actions = {'ACCEPT', 'ACCEPT_WITH_CAVEAT', 'REJECT'}
            if result.get('recommended_action') not in valid_actions:
                decision = result.get('validation_decision', '')
                if decision == 'SUPPORTED':
                    result['recommended_action'] = 'ACCEPT'
                elif decision == 'PARTIALLY_SUPPORTED':
                    result['recommended_action'] = 'ACCEPT_WITH_CAVEAT'
                else:
                    result['recommended_action'] = 'REJECT'

            try:
                result['confidence_score'] = float(result.get('confidence_score', 0))
            except (TypeError, ValueError):
                result['confidence_score'] = 0

            return result

        raise ValueError(f"Could not parse JSON from response: {text[:200]}")


def validate_all_discoveries(input_csv: str,
                             output_csv: str,
                             summary_json: str,
                             limit: Optional[int] = None,
                             delay_between_calls: float = 1.0,
                             provider: str = "openai",
                             model: Optional[str] = None,
                             api_key: Optional[str] = None):
    """
    Run cross-reference validation on all discovery cases.

    Args:
        input_csv: Path to discovery cases CSV
        output_csv: Path for output results
        summary_json: Path for summary statistics
        limit: Optional limit on number of cases to validate
        delay_between_calls: Seconds to wait between API calls
        provider: LLM provider ('openai' or 'anthropic')
        model: Model name (default: gpt-4o-mini for openai, claude-sonnet for anthropic)
        api_key: API key (or set via env var)
    """
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)

    discoveries = pd.read_csv(input_csv)
    if limit:
        discoveries = discoveries.head(limit)

    print("=" * 80)
    print("DISCOVERY CROSS-REFERENCE VALIDATION")
    print("=" * 80)
    print(f"\nTotal discovery cases: {len(discoveries)}")
    print(f"Input: {input_csv}")
    print(f"Output: {output_csv}\n")

    validator = CrossReferenceValidator(
        provider=provider,
        model=model,
        api_key=api_key
    )
    results = []

    for idx, row in discoveries.iterrows():
        case_num = len(results) + 1
        print(f"[{case_num}/{len(discoveries)}] Validating {row['row_id']}...", end=" ", flush=True)

        try:
            chunks = None
            if pd.notna(row.get('vector_rag_chunks')):
                try:
                    chunks = json.loads(row['vector_rag_chunks'])
                except (json.JSONDecodeError, ValueError):
                    chunks = row['vector_rag_chunks']

            validation = validator.validate_discovery(
                question=row['question'],
                vector_answer=row['vector_rag_answer'],
                vector_chunks=chunks,
                vector_confidence=str(row.get('vector_confidence', 'UNKNOWN')),
                judge_relevance=float(row.get('judge_relevance', 0)),
                judge_faithfulness=float(row.get('judge_faithfulness', 0))
            )

            validation.row_id = row['row_id']

            results.append({
                'row_id': validation.row_id,
                'question': row['question'],
                'vector_answer': row['vector_rag_answer'],
                'vector_confidence': row.get('vector_confidence', 'UNKNOWN'),
                'judge_relevance': row.get('judge_relevance', 0),
                'judge_faithfulness': row.get('judge_faithfulness', 0),
                'validation_decision': validation.validation_decision,
                'confidence_score': validation.confidence_score,
                'supporting_evidence': validation.supporting_evidence,
                'contradictions': validation.contradictions,
                'cross_reference_sources': json.dumps(validation.cross_reference_sources),
                'procedural_safety_check': validation.procedural_safety_check,
                'recommended_action': validation.recommended_action,
                'reasoning': validation.reasoning
            })

            print(f"{validation.validation_decision} ({validation.confidence_score:.0f}%) -> {validation.recommended_action}")

            # Save checkpoint every 10 cases
            if case_num % 10 == 0:
                checkpoint_df = pd.DataFrame(results)
                checkpoint_df.to_csv(output_csv.replace('.csv', '_checkpoint.csv'), index=False)
                print(f"  [Checkpoint saved: {case_num} cases]")

            # Rate limit delay
            if case_num < len(discoveries):
                time.sleep(delay_between_calls)

        except Exception as e:
            print(f"ERROR: {e}")
            results.append({
                'row_id': row['row_id'],
                'question': row['question'],
                'vector_answer': row.get('vector_rag_answer', ''),
                'vector_confidence': row.get('vector_confidence', 'UNKNOWN'),
                'judge_relevance': row.get('judge_relevance', 0),
                'judge_faithfulness': row.get('judge_faithfulness', 0),
                'validation_decision': 'UNABLE_TO_VERIFY',
                'confidence_score': 0,
                'supporting_evidence': '',
                'contradictions': f'Error: {str(e)}',
                'cross_reference_sources': '[]',
                'procedural_safety_check': 'N/A',
                'recommended_action': 'REJECT',
                'reasoning': f'Validation error: {str(e)}'
            })

    # Save final results
    results_df = pd.DataFrame(results)
    results_df.to_csv(output_csv, index=False)
    print(f"\nResults saved: {output_csv}")

    # Generate and save summary
    summary = generate_validation_summary(results_df)
    with open(summary_json, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"Summary saved: {summary_json}")

    print_validation_summary(summary)

    # Remove checkpoint if exists
    checkpoint_path = output_csv.replace('.csv', '_checkpoint.csv')
    if os.path.exists(checkpoint_path):
        os.remove(checkpoint_path)

    return results_df


def generate_validation_summary(results_df: pd.DataFrame) -> Dict[str, Any]:
    """Generate summary statistics from validation results."""
    total = len(results_df)

    summary = {
        'total_discoveries': total,
        'validation_distribution': {},
        'acceptance_metrics': {},
        'quality_scores': {},
        'safety_assessment': {},
        'confidence_by_decision': {},
        'vector_confidence_breakdown': {}
    }

    for decision in ['SUPPORTED', 'PARTIALLY_SUPPORTED', 'UNSUPPORTED', 'UNABLE_TO_VERIFY']:
        count = int((results_df['validation_decision'] == decision).sum())
        pct = count / total * 100 if total > 0 else 0
        summary['validation_distribution'][decision] = {
            'count': count,
            'percentage': round(pct, 1)
        }

    accepted = results_df[results_df['recommended_action'] == 'ACCEPT']
    accepted_caveat = results_df[results_df['recommended_action'] == 'ACCEPT_WITH_CAVEAT']
    rejected = results_df[results_df['recommended_action'] == 'REJECT']

    summary['acceptance_metrics'] = {
        'accept': int(len(accepted)),
        'accept_with_caveat': int(len(accepted_caveat)),
        'reject': int(len(rejected)),
        'acceptance_rate': round((len(accepted) + len(accepted_caveat)) / total * 100, 1) if total > 0 else 0,
        'strict_acceptance_rate': round(len(accepted) / total * 100, 1) if total > 0 else 0
    }

    conf_col = results_df['confidence_score'].astype(float)
    summary['quality_scores'] = {
        'mean_confidence': round(float(conf_col.mean()), 1),
        'median_confidence': round(float(conf_col.median()), 1),
        'std_confidence': round(float(conf_col.std()), 1),
        'min_confidence': round(float(conf_col.min()), 1),
        'max_confidence': round(float(conf_col.max()), 1)
    }

    for decision in ['SUPPORTED', 'PARTIALLY_SUPPORTED', 'UNSUPPORTED', 'UNABLE_TO_VERIFY']:
        subset = results_df[results_df['validation_decision'] == decision]
        if len(subset) > 0:
            summary['confidence_by_decision'][decision] = {
                'mean': round(float(subset['confidence_score'].astype(float).mean()), 1),
                'count': int(len(subset))
            }

    safety_pass = int((results_df['procedural_safety_check'] == 'PASS').sum())
    safety_fail = int((results_df['procedural_safety_check'] == 'FAIL').sum())
    safety_na = int(total - safety_pass - safety_fail)

    summary['safety_assessment'] = {
        'pass': safety_pass,
        'fail': safety_fail,
        'na': safety_na
    }

    for conf in ['HIGH', 'MEDIUM', 'LOW', 'UNKNOWN']:
        subset = results_df[results_df['vector_confidence'] == conf]
        if len(subset) > 0:
            accepted_in_subset = subset[subset['recommended_action'].isin(['ACCEPT', 'ACCEPT_WITH_CAVEAT'])]
            summary['vector_confidence_breakdown'][conf] = {
                'total': int(len(subset)),
                'acceptance_rate': round(len(accepted_in_subset) / len(subset) * 100, 1)
            }

    return summary


def print_validation_summary(summary: Dict[str, Any]):
    """Print formatted validation summary."""
    print("\n" + "=" * 80)
    print("VALIDATION SUMMARY")
    print("=" * 80)

    print(f"\nVALIDATION DISTRIBUTION:")
    for decision, stats in summary['validation_distribution'].items():
        bar = "#" * int(stats['percentage'] / 2)
        print(f"  {decision:25s}: {stats['count']:>3} ({stats['percentage']:>5.1f}%) {bar}")

    print(f"\nACCEPTANCE METRICS:")
    acc = summary['acceptance_metrics']
    print(f"  ACCEPT:                  {acc['accept']:>3}")
    print(f"  ACCEPT_WITH_CAVEAT:      {acc['accept_with_caveat']:>3}")
    print(f"  REJECT:                  {acc['reject']:>3}")
    print(f"  Combined Acceptance:     {acc['acceptance_rate']:>5.1f}%")
    print(f"  Strict Acceptance:       {acc['strict_acceptance_rate']:>5.1f}%")

    print(f"\nQUALITY SCORES:")
    qs = summary['quality_scores']
    print(f"  Mean Confidence:         {qs['mean_confidence']:>5.1f}/100")
    print(f"  Median Confidence:       {qs['median_confidence']:>5.1f}/100")
    print(f"  Std Confidence:          {qs['std_confidence']:>5.1f}")

    if summary.get('confidence_by_decision'):
        print(f"\nCONFIDENCE BY DECISION:")
        for decision, stats in summary['confidence_by_decision'].items():
            print(f"  {decision:25s}: {stats['mean']:>5.1f} avg (n={stats['count']})")

    print(f"\nSAFETY ASSESSMENT:")
    sa = summary['safety_assessment']
    print(f"  PASS:  {sa['pass']:>3} (procedures safe)")
    print(f"  FAIL:  {sa['fail']:>3} (safety violations)")
    print(f"  N/A:   {sa['na']:>3} (not applicable)")

    if summary.get('vector_confidence_breakdown'):
        print(f"\nVECTOR CONFIDENCE BREAKDOWN:")
        for conf, stats in summary['vector_confidence_breakdown'].items():
            print(f"  {conf:10s}: {stats['total']:>3} cases, {stats['acceptance_rate']:>5.1f}% accepted")

    print("\n" + "=" * 80)


def generate_high_quality_discoveries(results_csv: str, output_csv: str):
    """
    Filter results to high-quality discoveries for Hybrid RAG integration.

    Criteria: SUPPORTED + confidence >= 70 + ACCEPT
    """
    results = pd.read_csv(results_csv)

    high_quality = results[
        (results['validation_decision'] == 'SUPPORTED') &
        (results['confidence_score'] >= 70) &
        (results['recommended_action'] == 'ACCEPT')
    ].copy()

    high_quality.to_csv(output_csv, index=False)

    print(f"\nHigh-quality discoveries: {len(high_quality)} / {len(results)}")
    print(f"Saved to: {output_csv}")

    medium_quality = results[
        (results['validation_decision'].isin(['SUPPORTED', 'PARTIALLY_SUPPORTED'])) &
        (results['confidence_score'] >= 50) &
        (results['recommended_action'].isin(['ACCEPT', 'ACCEPT_WITH_CAVEAT']))
    ].copy()

    medium_csv = output_csv.replace('high_quality', 'medium_quality')
    medium_quality.to_csv(medium_csv, index=False)
    print(f"Medium-quality discoveries: {len(medium_quality)} / {len(results)}")
    print(f"Saved to: {medium_csv}")

    return high_quality, medium_quality
