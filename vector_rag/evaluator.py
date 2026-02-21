"""
Vector RAG Evaluator Module (v2 - Enhanced)

Evaluates generated answers using multiple metrics aligned with the KG-RAG evaluator:
- LLM-as-Judge (correctness, faithfulness, relevance, context_precision)
  - v2: Confidence-aware judge prompt that handles HIGH/MEDIUM/LOW answers
- Overlap metrics (BLEU, ROUGE)
- Semantic metrics (BERTScore, sentence similarity)
- Citation/Attribution metrics
  - v2: Dual-source tracking (KG vs Manual vs SCADA), claim-level precision
"""

import json
import logging
import os
import re
from typing import Dict, Any, List, Optional

import numpy as np
import pandas as pd

# Configure logging
logger = logging.getLogger(__name__)


class VectorRAGEvaluator:
    """
    Evaluate Vector RAG generated answers using multiple metrics.

    Aligned with KG-RAG evaluator for consistent comparison.
    v2 enhancements: confidence-aware judge, dual-source citations.
    """

    def __init__(
        self,
        llm_provider: str = "openai",
        llm_model: str = "gpt-4-turbo",
        llm_api_key: Optional[str] = None,
        temperature: float = 0.0,
        enable_llm_judge: bool = True,
        enable_semantic_metrics: bool = True
    ):
        """
        Initialize evaluator.

        Args:
            llm_provider: LLM provider for judge ('openai' or 'anthropic')
            llm_model: Model for LLM judge
            llm_api_key: API key (uses env var if None)
            temperature: LLM temperature for judge
            enable_llm_judge: Whether to run LLM judge (can be slow)
            enable_semantic_metrics: Whether to compute BERTScore/similarity
        """
        self.llm_provider = llm_provider
        self.llm_model = llm_model
        self.temperature = temperature
        self.enable_llm_judge = enable_llm_judge
        self.enable_semantic_metrics = enable_semantic_metrics

        # Initialize LLM client for judge
        self._llm_client = None
        if enable_llm_judge:
            self._init_llm_client(llm_api_key)

        # Initialize scorers (lazy loading)
        self._rouge_scorer = None
        self._sentence_model = None

        logger.info(f"Evaluator initialized (llm_judge={enable_llm_judge}, semantic={enable_semantic_metrics})")

    def _init_llm_client(self, api_key: Optional[str] = None):
        """Initialize LLM client for judge."""
        if self.llm_provider == "openai":
            try:
                from openai import OpenAI
                api_key = api_key or os.environ.get("OPENAI_API_KEY")
                self._llm_client = OpenAI(api_key=api_key)
            except ImportError:
                logger.warning("OpenAI package not installed, LLM judge disabled")
                self.enable_llm_judge = False
        elif self.llm_provider == "anthropic":
            try:
                from anthropic import Anthropic
                api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
                self._llm_client = Anthropic(api_key=api_key)
            except ImportError:
                logger.warning("Anthropic package not installed, LLM judge disabled")
                self.enable_llm_judge = False

    def _get_rouge_scorer(self):
        """Lazy load ROUGE scorer."""
        if self._rouge_scorer is None:
            try:
                from rouge_score import rouge_scorer
                self._rouge_scorer = rouge_scorer.RougeScorer(
                    ['rouge1', 'rouge2', 'rougeL'],
                    use_stemmer=True
                )
            except ImportError:
                logger.warning("rouge_score not installed")
        return self._rouge_scorer

    def _get_sentence_model(self):
        """Lazy load sentence transformer."""
        if self._sentence_model is None and self.enable_semantic_metrics:
            try:
                from sentence_transformers import SentenceTransformer
                self._sentence_model = SentenceTransformer('all-MiniLM-L6-v2')
            except ImportError:
                logger.warning("sentence_transformers not installed")
        return self._sentence_model

    def evaluate(
        self,
        question: str,
        generated_answer: str,
        gold_answer: Optional[str] = None,
        retrieved_chunks: Optional[List[Dict]] = None,
        citations: Optional[List[Dict]] = None,
        vector_confidence: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Comprehensive evaluation of generated answer.

        Args:
            question: Original question
            generated_answer: Generated answer text
            gold_answer: Gold/reference answer (if available)
            retrieved_chunks: List of retrieved chunks
            citations: List of extracted citations
            vector_confidence: Confidence level from Vector RAG v2 (HIGH/MEDIUM/LOW)

        Returns:
            Dictionary with all evaluation metrics
        """
        result = {
            'llm_judge': {},
            'overlap_metrics': {},
            'semantic_metrics': {},
            'citation_metrics': {},
            'error': None
        }

        try:
            # LLM-as-judge evaluation (v2: confidence-aware)
            if self.enable_llm_judge and gold_answer:
                logger.debug("Running LLM judge evaluation")
                result['llm_judge'] = self.llm_judge(
                    question, generated_answer, gold_answer, retrieved_chunks,
                    vector_confidence=vector_confidence
                )

            # Overlap metrics (BLEU, ROUGE) - only if gold answer available
            if gold_answer:
                logger.debug("Computing overlap metrics")
                result['overlap_metrics'] = self.compute_overlap_metrics(
                    gold_answer, generated_answer
                )

            # Semantic metrics (BERTScore, sentence similarity)
            if self.enable_semantic_metrics and gold_answer:
                logger.debug("Computing semantic metrics")
                result['semantic_metrics'] = self.compute_semantic_metrics(
                    gold_answer, generated_answer
                )

            # Citation/Attribution metrics (v2: dual-source tracking)
            if retrieved_chunks:
                logger.debug("Computing citation metrics")
                result['citation_metrics'] = self.compute_citation_metrics(
                    generated_answer, citations or [], retrieved_chunks
                )

        except Exception as e:
            logger.error(f"Evaluation error: {e}")
            result['error'] = str(e)

        return result

    def llm_judge(
        self,
        question: str,
        generated_answer: str,
        gold_answer: str,
        retrieved_chunks: Optional[List[Dict]] = None,
        vector_confidence: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        LLM-as-judge evaluation with confidence-aware scoring.

        Evaluates on same dimensions as KG-RAG:
        - correctness (0-5)
        - faithfulness (0-5)
        - relevance (0-5)
        - context_precision (0-5)

        v2: Includes confidence_assessment and confidence-specific error tags.

        Args:
            question: Original question
            generated_answer: Generated answer text
            gold_answer: Gold/reference answer
            retrieved_chunks: List of retrieved chunks
            vector_confidence: Confidence level (HIGH/MEDIUM/LOW/None)

        Returns:
            Dictionary with judge scores, error tags, and confidence assessment
        """
        result = {
            'correctness': None,
            'faithfulness': None,
            'relevance': None,
            'context_precision': None,
            'explanations': [],
            'error_tags': [],
            'confidence_assessment': None,
            'raw_response': '',
            'parse_error': None
        }

        if not self._llm_client:
            result['parse_error'] = "LLM client not initialized"
            return result

        try:
            # Build confidence-aware prompt
            prompt = self._build_judge_prompt(
                question, generated_answer, gold_answer, retrieved_chunks,
                vector_confidence=vector_confidence
            )

            # Call LLM
            if self.llm_provider == "openai":
                response = self._llm_client.chat.completions.create(
                    model=self.llm_model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=self.temperature,
                    max_tokens=2000
                )
                response_text = response.choices[0].message.content
            else:  # anthropic
                response = self._llm_client.messages.create(
                    model=self.llm_model,
                    max_tokens=2000,
                    messages=[{"role": "user", "content": prompt}]
                )
                response_text = response.content[0].text

            result['raw_response'] = response_text

            # Parse response
            judge_json = self._parse_judge_response(response_text)
            if judge_json:
                result.update(judge_json)
            else:
                result['parse_error'] = 'Failed to parse judge response'

        except Exception as e:
            logger.error(f"LLM judge error: {e}")
            result['parse_error'] = str(e)

        return result

    def _build_judge_prompt(
        self,
        question: str,
        generated_answer: str,
        gold_answer: str,
        retrieved_chunks: Optional[List[Dict]],
        vector_confidence: Optional[str] = None
    ) -> str:
        """
        Build prompt for LLM judge (aligned with KG-RAG evaluator).

        v2: Includes confidence-aware scoring instructions that don't penalize
        MEDIUM confidence answers that appropriately caveat limitations.

        Args:
            question: Original question
            generated_answer: Generated answer text
            gold_answer: Gold/reference answer
            retrieved_chunks: List of retrieved chunks
            vector_confidence: Confidence level (HIGH/MEDIUM/LOW/None)

        Returns:
            Formatted judge prompt string
        """
        # Format retrieved context
        context_str = ""
        if retrieved_chunks:
            context_parts = []
            for i, chunk in enumerate(retrieved_chunks, 1):
                source = chunk.get('source', 'unknown')
                section = chunk.get('section', 'unknown')
                text = chunk.get('text', '')[:500]  # Truncate long chunks
                context_parts.append(f"[{i}] Source: {source} | Section: {section}\n{text}")
            context_str = "\n\n".join(context_parts)

        # Build confidence-specific guidance
        confidence_guidance = ""
        if vector_confidence:
            conf_upper = vector_confidence.upper()
            confidence_guidance = f"""
**System Confidence Level:** {conf_upper}

**CRITICAL CONFIDENCE-AWARE SCORING INSTRUCTIONS:**
"""
            if conf_upper == "HIGH":
                confidence_guidance += """- The system expressed HIGH confidence. Evaluate strictly against the gold answer.
- If the answer is correct and complete, score correctness 4-5.
- If the answer is wrong despite HIGH confidence, tag as "over_confidence" and score correctness 0-2.
- HIGH confidence with errors is worse than MEDIUM confidence with caveats."""
            elif conf_upper == "MEDIUM":
                confidence_guidance += """- The system expressed MEDIUM confidence with caveats about limitations.
- CRITICAL: Do NOT penalize MEDIUM confidence answers that say "exact value not in context" or "recommend consulting manual" if general guidance is helpful.
- If the answer provides useful partial information with appropriate caveats, score correctness 3-4 (NOT 0-2).
- If the answer is actually complete despite MEDIUM confidence, tag as "under_confidence".
- MEDIUM answers that provide relevant general guidance deserve 3-4/5 even if specifics are missing.
- Only score 0-2 if the answer is factually wrong, not just cautious."""
            elif conf_upper == "LOW":
                confidence_guidance += """- The system expressed LOW confidence (near-abstention).
- If the system correctly identified it cannot answer and suggested where to look, this is acceptable behavior.
- Score relevance based on whether the redirection/suggestion is helpful.
- If the system abstained but could have answered from context, tag as "over_abstention".
- If the gold answer also abstains, score correctness 3-5 for appropriate abstention."""

        prompt = f"""You are an expert judge evaluating a RAG (Retrieval-Augmented Generation) question-answering system for wind turbine maintenance.

**Question:** {question}

**Gold Answer (Reference):**
{gold_answer}

**Generated Answer:**
{generated_answer}

**Retrieved Context Used:**
{context_str if context_str else "No context provided"}
{confidence_guidance}

**Your Task:**
Evaluate the generated answer compared to the gold answer on the following dimensions (0-5 scale):

1. **Correctness** (0-5): How factually correct is the generated answer compared to the gold answer?
   - 0: Completely wrong or contradicts gold answer
   - 1: Mostly wrong, very little correct information
   - 2: Some correct elements but significant errors or omissions
   - 3: Partially correct, captures key points but misses some details
   - 4: Mostly correct with minor omissions or imprecisions
   - 5: Fully correct, matches gold answer in substance

2. **Faithfulness** (0-5): How well does the generated answer stay grounded in the retrieved context?
   - 0: Contains many claims not supported by context
   - 3: Mostly supported by context
   - 5: All claims fully supported by retrieved context

3. **Relevance** (0-5): How relevant is the generated answer to the question?
   - 0: Completely irrelevant or off-topic
   - 3: Partially relevant
   - 5: Fully relevant and addresses the question

4. **Context Precision** (0-5): How well does the generated answer use the relevant context?
   - 0: Ignores relevant context or uses irrelevant parts
   - 3: Uses some relevant context
   - 5: Precisely uses all relevant context

**Error Tags** (select all that apply):
- hallucination: Made up information not in context or gold answer
- wrong_entity: Referenced incorrect entities or components
- incomplete: Missing key information from gold answer
- citation_mismatch: Citations don't match the claims
- format_error: Response format issues
- irrelevant_context: Used irrelevant context chunks
- abstention_error: Incorrectly abstained or should have abstained
- over_abstention: Could have provided helpful guidance but abstained instead
- under_confidence: Marked MEDIUM/LOW confidence but answer is actually complete and correct
- over_confidence: Marked HIGH confidence but answer has significant errors

**Response Format (JSON only, no other text):**
{{
  "correctness": <0-5>,
  "faithfulness": <0-5>,
  "relevance": <0-5>,
  "context_precision": <0-5>,
  "explanations": ["<brief explanation for each score>"],
  "error_tags": ["<applicable tags>"],
  "confidence_assessment": "<appropriate|over_confident|under_confident|correct_abstention>"
}}"""

        return prompt

    def _parse_judge_response(self, response_text: str) -> Optional[Dict[str, Any]]:
        """Parse judge response JSON."""
        try:
            text = response_text.strip()

            # Remove markdown code blocks
            if '```' in text:
                # Find JSON between code blocks
                match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', text, re.DOTALL)
                if match:
                    text = match.group(1)
                else:
                    # Remove code block markers
                    text = re.sub(r'```(?:json)?', '', text).strip()

            # Find JSON object
            start = text.find('{')
            end = text.rfind('}') + 1

            if start >= 0 and end > start:
                json_str = text[start:end]
                return json.loads(json_str)
            return None

        except Exception as e:
            logger.error(f"Judge response parse error: {e}")
            return None

    def compute_overlap_metrics(self, gold_text: str, generated_text: str) -> Dict[str, float]:
        """
        Compute overlap metrics (BLEU, ROUGE).

        Aligned with KG-RAG evaluator metrics.
        """
        result = {
            'bleu': 0.0,
            'rouge1_f1': 0.0,
            'rouge1_precision': 0.0,
            'rouge1_recall': 0.0,
            'rouge2_f1': 0.0,
            'rouge2_precision': 0.0,
            'rouge2_recall': 0.0,
            'rougeL_f1': 0.0,
            'rougeL_precision': 0.0,
            'rougeL_recall': 0.0
        }

        if not gold_text or not generated_text:
            return result

        try:
            # BLEU score
            from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
            reference = gold_text.split()
            candidate = generated_text.split()
            smoothing = SmoothingFunction().method1
            result['bleu'] = sentence_bleu([reference], candidate, smoothing_function=smoothing)
        except ImportError:
            logger.warning("NLTK not installed, skipping BLEU")
        except Exception as e:
            logger.error(f"BLEU computation error: {e}")

        try:
            # ROUGE scores
            scorer = self._get_rouge_scorer()
            if scorer:
                rouge_scores = scorer.score(gold_text, generated_text)

                result['rouge1_f1'] = rouge_scores['rouge1'].fmeasure
                result['rouge1_precision'] = rouge_scores['rouge1'].precision
                result['rouge1_recall'] = rouge_scores['rouge1'].recall

                result['rouge2_f1'] = rouge_scores['rouge2'].fmeasure
                result['rouge2_precision'] = rouge_scores['rouge2'].precision
                result['rouge2_recall'] = rouge_scores['rouge2'].recall

                result['rougeL_f1'] = rouge_scores['rougeL'].fmeasure
                result['rougeL_precision'] = rouge_scores['rougeL'].precision
                result['rougeL_recall'] = rouge_scores['rougeL'].recall
        except Exception as e:
            logger.error(f"ROUGE computation error: {e}")

        return result

    def compute_semantic_metrics(self, gold_text: str, generated_text: str) -> Dict[str, float]:
        """
        Compute semantic metrics (BERTScore, sentence similarity).

        Aligned with KG-RAG evaluator metrics.
        """
        result = {
            'bertscore_precision': 0.0,
            'bertscore_recall': 0.0,
            'bertscore_f1': 0.0,
            'sentence_similarity': 0.0
        }

        if not gold_text or not generated_text:
            return result

        # BERTScore
        try:
            from bert_score import score as bert_score_fn
            P, R, F1 = bert_score_fn([generated_text], [gold_text], lang='en', verbose=False)
            result['bertscore_precision'] = float(P[0])
            result['bertscore_recall'] = float(R[0])
            result['bertscore_f1'] = float(F1[0])
        except ImportError:
            logger.warning("bert_score not installed")
        except Exception as e:
            logger.error(f"BERTScore computation error: {e}")

        # Sentence similarity
        try:
            model = self._get_sentence_model()
            if model:
                embeddings = model.encode([gold_text, generated_text])
                similarity = np.dot(embeddings[0], embeddings[1]) / (
                    np.linalg.norm(embeddings[0]) * np.linalg.norm(embeddings[1])
                )
                result['sentence_similarity'] = float(similarity)
        except Exception as e:
            logger.error(f"Sentence similarity error: {e}")

        return result

    def _extract_claims(self, answer_text: str) -> List[str]:
        """
        Extract factual claims from an answer for citation analysis.

        Splits answer into sentences, filters out meta-statements (caveats,
        recommendations, hedging language) to isolate factual claims.

        Args:
            answer_text: The generated answer text

        Returns:
            List of factual claim sentences
        """
        if not answer_text:
            return []

        # Split into sentences
        sentences = re.split(r'(?<=[.!?])\s+', answer_text.strip())

        # Filter out meta-statements
        meta_patterns = [
            r'^however[,\s]',
            r'^note\s*:',
            r'^please\s+(?:consult|refer|check|see)',
            r'^consult\s',
            r'^for\s+(?:more|further|additional)\s+(?:information|details)',
            r'^this\s+(?:information|answer|response)\s+(?:is|may|should)',
            r'^recommend',
            r'^it\s+is\s+recommend',
            r'^the\s+(?:exact|specific)\s+(?:value|detail|specification)\s+(?:is\s+)?not\s+',
            r'^insufficient\s+information',
            r'^based\s+on\s+(?:the\s+)?(?:available|provided)\s+(?:context|information)',
            r'^I\s+(?:cannot|could\s+not)',
            r'^\[?source:',
        ]

        claims = []
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence or len(sentence) < 10:
                continue

            # Skip meta-statements
            is_meta = False
            sentence_lower = sentence.lower()
            for pattern in meta_patterns:
                if re.match(pattern, sentence_lower):
                    is_meta = True
                    break

            if not is_meta:
                claims.append(sentence)

        return claims

    def _categorize_citation_source(self, citation_text: str) -> str:
        """
        Categorize a citation into KG, Manual, SCADA, or Other.

        Args:
            citation_text: Citation string (e.g., "[Source: kg, Section: ...]")

        Returns:
            Source category: 'kg', 'manual', 'scada', or 'other'
        """
        text_lower = citation_text.lower()

        # KG sources
        if any(kw in text_lower for kw in ['kg', 'knowledge graph', 'graph', 'tier1', 'tier3',
                                             'fault', 'alarm', 'feature', 'crossref', 'xref']):
            return 'kg'

        # Manual sources
        if any(kw in text_lower for kw in ['manual', 'document', 'procedure', 'section',
                                             'tier2', 'path #', 'lesson']):
            return 'manual'

        # SCADA sources
        if any(kw in text_lower for kw in ['scada', 'sensor', 'measurement', 'signal']):
            return 'scada'

        return 'other'

    def compute_citation_metrics(
        self,
        generated_answer: str,
        citations: List[Dict],
        retrieved_chunks: List[Dict]
    ) -> Dict[str, Any]:
        """
        Compute citation/attribution metrics with dual-source tracking.

        v2 enhancements:
        - Tracks KG vs Manual vs SCADA citations separately
        - Detects dual-source answers (uses both KG AND Manual)
        - Computes claim-level citation precision
        - Reports unsupported claim rate

        Args:
            generated_answer: Generated answer text
            citations: List of extracted citation dicts
            retrieved_chunks: List of retrieved chunk dicts

        Returns:
            Dictionary with citation metrics including source breakdown
        """
        result = {
            'num_citations': 0,
            'num_chunks_retrieved': len(retrieved_chunks),
            'citation_coverage': 0.0,
            'unique_sources_cited': 0,
            'sources_distribution': {},
            # v2: dual-source tracking
            'kg_citations': 0,
            'manual_citations': 0,
            'scada_citations': 0,
            'other_citations': 0,
            'dual_source_answer': False,
            # v2: claim-level metrics
            'num_claims': 0,
            'num_cited_claims': 0,
            'citation_precision': 0.0,
            'unsupported_claim_rate': 0.0,
        }

        try:
            # Extract inline citations from the answer text as well
            inline_citations = re.findall(
                r'\[Source:\s*([^,\]]+)(?:,\s*Section:\s*([^,\]]+))?(?:,\s*Chunk:\s*([^\]]+))?\]',
                generated_answer
            )

            # Combine explicit citations with inline ones
            all_citation_texts = []
            for cit in citations:
                if isinstance(cit, dict):
                    source = cit.get('source', '')
                    section = cit.get('section', '')
                    chunk_id = cit.get('chunk_id', '')
                    all_citation_texts.append(f"Source: {source}, Section: {section}, Chunk: {chunk_id}")
                elif isinstance(cit, str):
                    all_citation_texts.append(cit)

            for source, section, chunk_id in inline_citations:
                all_citation_texts.append(f"Source: {source}, Section: {section}, Chunk: {chunk_id}")

            # Deduplicate
            unique_citations = list(set(all_citation_texts))
            result['num_citations'] = len(unique_citations)

            if not unique_citations:
                # Still compute claim metrics even without citations
                claims = self._extract_claims(generated_answer)
                result['num_claims'] = len(claims)
                result['unsupported_claim_rate'] = 1.0 if claims else 0.0
                return result

            # Categorize citations by source type
            cited_sources_set = set()
            source_type_counts = {'kg': 0, 'manual': 0, 'scada': 0, 'other': 0}

            for cit_text in unique_citations:
                category = self._categorize_citation_source(cit_text)
                source_type_counts[category] += 1

                # Extract source name for unique sources
                source_match = re.search(r'Source:\s*([^,\]]+)', cit_text)
                if source_match:
                    cited_sources_set.add(source_match.group(1).strip().lower())

            result['kg_citations'] = source_type_counts['kg']
            result['manual_citations'] = source_type_counts['manual']
            result['scada_citations'] = source_type_counts['scada']
            result['other_citations'] = source_type_counts['other']
            result['unique_sources_cited'] = len(cited_sources_set)
            result['sources_distribution'] = source_type_counts

            # Detect dual-source answers (uses both KG and Manual)
            has_kg = source_type_counts['kg'] > 0
            has_manual = source_type_counts['manual'] > 0
            result['dual_source_answer'] = has_kg and has_manual

            # Citation coverage (how many retrieved chunks are cited)
            if retrieved_chunks:
                cited_chunk_ids = set()
                for cit_text in unique_citations:
                    chunk_match = re.search(r'Chunk:\s*([^,\]\s]+)', cit_text)
                    if chunk_match:
                        cited_chunk_ids.add(chunk_match.group(1).strip())

                retrieved_chunk_ids = set(
                    c.get('chunk_id', '') for c in retrieved_chunks if c.get('chunk_id')
                )

                if retrieved_chunk_ids:
                    overlap = cited_chunk_ids & retrieved_chunk_ids
                    result['citation_coverage'] = len(overlap) / len(retrieved_chunk_ids)

            # Claim-level citation precision
            claims = self._extract_claims(generated_answer)
            result['num_claims'] = len(claims)

            if claims:
                # Check which claims have a citation nearby (within same sentence or next)
                cited_claims = 0
                for claim in claims:
                    # A claim is "cited" if it contains a citation or the answer has a citation
                    # referencing content that appears in this claim
                    if re.search(r'\[Source:', claim):
                        cited_claims += 1
                    elif any(cit_text.lower() in generated_answer.lower()
                             for cit_text in unique_citations[:5]):
                        # Citation exists in the answer - attribute proportionally
                        cited_claims += 0.5

                result['num_cited_claims'] = int(cited_claims)
                result['citation_precision'] = cited_claims / len(claims) if claims else 0.0
                result['unsupported_claim_rate'] = 1.0 - result['citation_precision']

        except Exception as e:
            logger.error(f"Citation metrics error: {e}")

        return result


def _convert_to_native_types(obj):
    """Convert numpy/pandas types to native Python types for JSON serialization."""
    import numpy as np

    if isinstance(obj, dict):
        return {k: _convert_to_native_types(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_convert_to_native_types(v) for v in obj]
    elif isinstance(obj, (np.integer, np.int64, np.int32)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float64, np.float32)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, (np.bool_,)):
        return bool(obj)
    elif pd.isna(obj):
        return None
    else:
        return obj


def generate_results_summary(results_df) -> Dict[str, Any]:
    """
    Generate comprehensive summary statistics from results DataFrame.

    Args:
        results_df: pandas DataFrame with evaluation results

    Returns:
        Dictionary with summary statistics
    """
    summary = {
        'total_queries': int(len(results_df)),
        'successful_queries': 0,
        'failed_queries': 0,
        'abstention_rate': 0.0,
        'avg_citations': 0.0,
        'avg_chunks_retrieved': 0.0,
        'avg_top_similarity': 0.0,
        'llm_judge_scores': {},
        'overlap_metrics': {},
        'semantic_metrics': {},
        'error_distribution': {},
        'source_distribution': {},
        'model_info': {},
        # v2 additions
        'confidence_distribution': {},
        'discovery_count': 0,
        'discovery_rate': 0.0,
    }

    try:
        # Basic counts
        if 'vector_rag_error' in results_df.columns:
            summary['failed_queries'] = int(results_df['vector_rag_error'].notna().sum())
            summary['successful_queries'] = int(summary['total_queries'] - summary['failed_queries'])

        # Abstention rate
        if 'vector_rag_abstention' in results_df.columns:
            abstentions = int(results_df['vector_rag_abstention'].fillna(False).astype(bool).sum())
            summary['abstention_rate'] = float(abstentions / summary['total_queries']) if summary['total_queries'] > 0 else 0.0

        # Citation stats
        if 'vector_rag_num_citations' in results_df.columns:
            summary['avg_citations'] = float(results_df['vector_rag_num_citations'].mean())

        if 'vector_rag_chunks_retrieved' in results_df.columns:
            summary['avg_chunks_retrieved'] = float(results_df['vector_rag_chunks_retrieved'].mean())

        if 'vector_rag_top_chunk_similarity' in results_df.columns:
            summary['avg_top_similarity'] = float(results_df['vector_rag_top_chunk_similarity'].mean())

        # LLM Judge scores (if available)
        judge_cols = ['judge_correctness', 'judge_faithfulness', 'judge_relevance', 'judge_context_precision']
        for col in judge_cols:
            if col in results_df.columns:
                values = results_df[col].dropna()
                if len(values) > 0:
                    metric_name = col.replace('judge_', '')
                    summary['llm_judge_scores'][metric_name] = {
                        'mean': float(values.mean()),
                        'std': float(values.std()),
                        'min': float(values.min()),
                        'max': float(values.max())
                    }

        # Overlap metrics
        overlap_cols = ['bleu', 'rouge1_f1', 'rouge2_f1', 'rougeL_f1']
        for col in overlap_cols:
            if col in results_df.columns:
                values = results_df[col].dropna()
                if len(values) > 0:
                    summary['overlap_metrics'][col] = {
                        'mean': float(values.mean()),
                        'std': float(values.std())
                    }

        # Semantic metrics
        semantic_cols = ['bertscore_f1', 'sentence_similarity']
        for col in semantic_cols:
            if col in results_df.columns:
                values = results_df[col].dropna()
                if len(values) > 0:
                    summary['semantic_metrics'][col] = {
                        'mean': float(values.mean()),
                        'std': float(values.std())
                    }

        # v2: Confidence distribution
        if 'vector_confidence' in results_df.columns:
            conf_counts = results_df['vector_confidence'].fillna('UNKNOWN').value_counts().to_dict()
            summary['confidence_distribution'] = {str(k): int(v) for k, v in conf_counts.items()}

        # v2: Discovery count
        if 'is_discovery' in results_df.columns:
            discoveries = results_df['is_discovery'].fillna(False).astype(bool).sum()
            summary['discovery_count'] = int(discoveries)
            summary['discovery_rate'] = float(discoveries / summary['total_queries']) if summary['total_queries'] > 0 else 0.0

        # Model info
        if 'vector_rag_provider' in results_df.columns:
            summary['model_info']['provider'] = str(results_df['vector_rag_provider'].iloc[0]) if len(results_df) > 0 else 'unknown'
        if 'vector_rag_model' in results_df.columns:
            summary['model_info']['model'] = str(results_df['vector_rag_model'].iloc[0]) if len(results_df) > 0 else 'unknown'

    except Exception as e:
        logger.error(f"Error generating summary: {e}")
        summary['summary_error'] = str(e)

    # Convert all numpy types to native Python types
    return _convert_to_native_types(summary)


def print_results_summary(summary: Dict[str, Any]) -> str:
    """
    Format results summary as printable string.

    Args:
        summary: Summary dictionary from generate_results_summary

    Returns:
        Formatted summary string
    """
    lines = []
    lines.append("=" * 70)
    lines.append("VECTOR RAG PIPELINE - RESULTS SUMMARY")
    lines.append("=" * 70)

    # Basic stats
    lines.append(f"\n{'PROCESSING STATISTICS':^70}")
    lines.append("-" * 70)
    lines.append(f"  Total Queries:        {summary['total_queries']:,}")
    lines.append(f"  Successful:           {summary['successful_queries']:,}")
    lines.append(f"  Failed:               {summary['failed_queries']:,}")
    lines.append(f"  Abstention Rate:      {summary['abstention_rate']:.1%}")

    # v2: Confidence distribution
    if summary.get('confidence_distribution'):
        lines.append(f"\n{'CONFIDENCE DISTRIBUTION':^70}")
        lines.append("-" * 70)
        for conf, count in sorted(summary['confidence_distribution'].items()):
            pct = count / summary['total_queries'] * 100 if summary['total_queries'] > 0 else 0
            lines.append(f"  {conf:20s}  {count:5d}  ({pct:.1f}%)")

    # v2: Discovery stats
    if summary.get('discovery_count', 0) > 0:
        lines.append(f"\n{'DISCOVERY CASES':^70}")
        lines.append("-" * 70)
        lines.append(f"  Discovery Count:      {summary['discovery_count']:,}")
        lines.append(f"  Discovery Rate:       {summary['discovery_rate']:.1%}")

    # Retrieval stats
    lines.append(f"\n{'RETRIEVAL STATISTICS':^70}")
    lines.append("-" * 70)
    lines.append(f"  Avg Chunks Retrieved: {summary['avg_chunks_retrieved']:.2f}")
    lines.append(f"  Avg Top Similarity:   {summary['avg_top_similarity']:.4f}")
    lines.append(f"  Avg Citations:        {summary['avg_citations']:.2f}")

    # LLM Judge scores
    if summary['llm_judge_scores']:
        lines.append(f"\n{'LLM JUDGE SCORES (0-5 scale)':^70}")
        lines.append("-" * 70)
        for metric, stats in summary['llm_judge_scores'].items():
            lines.append(f"  {metric.capitalize():20s}  Mean: {stats['mean']:.2f}  Std: {stats['std']:.2f}")

    # Overlap metrics
    if summary['overlap_metrics']:
        lines.append(f"\n{'OVERLAP METRICS':^70}")
        lines.append("-" * 70)
        for metric, stats in summary['overlap_metrics'].items():
            lines.append(f"  {metric:20s}  Mean: {stats['mean']:.4f}  Std: {stats['std']:.4f}")

    # Semantic metrics
    if summary['semantic_metrics']:
        lines.append(f"\n{'SEMANTIC METRICS':^70}")
        lines.append("-" * 70)
        for metric, stats in summary['semantic_metrics'].items():
            lines.append(f"  {metric:20s}  Mean: {stats['mean']:.4f}  Std: {stats['std']:.4f}")

    # Model info
    if summary['model_info']:
        lines.append(f"\n{'MODEL INFORMATION':^70}")
        lines.append("-" * 70)
        lines.append(f"  Provider:             {summary['model_info'].get('provider', 'N/A')}")
        lines.append(f"  Model:                {summary['model_info'].get('model', 'N/A')}")

    lines.append("\n" + "=" * 70)

    return "\n".join(lines)
