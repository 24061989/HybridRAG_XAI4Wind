"""Evaluation module with LLM-as-judge and various metrics."""
import json
import logging
from typing import Dict, Any, List, Tuple
from .llm_client import LLMClient
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer
from bert_score import score as bert_score
from sentence_transformers import SentenceTransformer
import numpy as np

logger = logging.getLogger(__name__)


class Evaluator:
    """Evaluate generated answers using multiple metrics."""
    
    def __init__(self,
                 client: LLMClient,
                 model: str = "gpt-4",
                 judge_prompt_template: str = None,
                 attribution_prompt_template: str = None,
                 temperature: float = 0.0):
        """Initialize evaluator.
        
        Args:
            client: OpenAI LLM client
            model: LLM model for judge (e.g., 'gpt-4', 'gpt-4-turbo', 'gpt-3.5-turbo')
            judge_prompt_template: Path to judge prompt template
            attribution_prompt_template: Path to attribution prompt template
            temperature: LLM temperature
        """
        self.client = client
        self.model = model
        self.judge_prompt_template = judge_prompt_template
        self.attribution_prompt_template = attribution_prompt_template
        self.temperature = temperature
        
        # Initialize ROUGE scorer
        self.rouge_scorer = rouge_scorer.RougeScorer(
            ['rouge1', 'rouge2', 'rougeL'],
            use_stemmer=True
        )
        
        # Initialize sentence transformer for semantic similarity
        self.sentence_model = SentenceTransformer('all-MiniLM-L6-v2')
        
        logger.info("Evaluator initialized")
    
    def evaluate(self,
                question: str,
                gold_answer: Dict[str, Any],
                generated_answer: Dict[str, Any],
                gold_snippets: List[Dict],
                generated_snippets: List[Dict]) -> Dict[str, Any]:
        """Comprehensive evaluation of generated answer vs gold answer.
        
        Args:
            question: Original question
            gold_answer: Gold answer dictionary
            generated_answer: Generated answer dictionary
            gold_snippets: Gold evidence snippets
            generated_snippets: Generated evidence snippets
        
        Returns:
            Dictionary with all evaluation metrics
        """
        result = {
            'llm_judge': {},
            'attribution_quality': {},
            'overlap_metrics': {},
            'semantic_metrics': {},
            'error': None
        }
        
        try:
            # LLM-as-judge evaluation
            logger.debug("Running LLM judge evaluation")
            result['llm_judge'] = self.llm_judge(
                question, gold_answer, generated_answer, 
                gold_snippets, generated_snippets
            )
            
            # Attribution quality
            logger.debug("Computing attribution quality")
            result['attribution_quality'] = self.evaluate_attribution(
                generated_answer, generated_snippets
            )
            
            # Overlap metrics (BLEU, ROUGE)
            logger.debug("Computing overlap metrics")
            result['overlap_metrics'] = self.compute_overlap_metrics(
                gold_answer.get('answer', ''),
                generated_answer.get('answer', '')
            )
            
            # Semantic metrics (BERTScore, SentenceTransformer)
            logger.debug("Computing semantic metrics")
            result['semantic_metrics'] = self.compute_semantic_metrics(
                gold_answer.get('answer', ''),
                generated_answer.get('answer', '')
            )
            
        except Exception as e:
            logger.error(f"Evaluation error: {e}")
            result['error'] = str(e)
        
        return result
    
    def llm_judge(self,
                  question: str,
                  gold_answer: Dict[str, Any],
                  generated_answer: Dict[str, Any],
                  gold_snippets: List[Dict],
                  generated_snippets: List[Dict]) -> Dict[str, Any]:
        """LLM-as-judge evaluation.
        
        Args:
            question: Original question
            gold_answer: Gold answer dictionary
            generated_answer: Generated answer dictionary
            gold_snippets: Gold evidence snippets
            generated_snippets: Generated evidence snippets
        
        Returns:
            Dictionary with judge scores and error tags
        """
        result = {
            'correctness': 0,
            'faithfulness': 0,
            'relevance': 0,
            'context_precision': 0,
            'explanations': [],
            'error_tags': [],
            'raw_response': '',
            'parse_error': None
        }
        
        try:
            # Build prompt
            prompt = self._build_judge_prompt(
                question, gold_answer, generated_answer,
                gold_snippets, generated_snippets
            )
            
            # Call LLM
            response = self.client.chat_llm(
                messages=[{"role": "user", "content": prompt}],
                llm_name=self.model,
                temperature=self.temperature,
                max_tokens=2000
            )
            
            result['raw_response'] = response.content
            
            # Parse response
            judge_json = self._parse_judge_response(response.content)
            
            if judge_json:
                result.update(judge_json)
            else:
                result['parse_error'] = 'Failed to parse judge response'
        
        except Exception as e:
            logger.error(f"LLM judge error: {e}")
            result['parse_error'] = str(e)
        
        return result
    
    def _build_judge_prompt(self,
                           question: str,
                           gold_answer: Dict,
                           generated_answer: Dict,
                           gold_snippets: List[Dict],
                           generated_snippets: List[Dict]) -> str:
        """Build prompt for LLM judge."""
        
        # If template provided, use it
        if self.judge_prompt_template:
            with open(self.judge_prompt_template, 'r') as f:
                template = f.read()
                return template.format(
                    question=question,
                    gold_answer=json.dumps(gold_answer, indent=2),
                    generated_answer=json.dumps(generated_answer, indent=2),
                    gold_snippets=self._format_snippets(gold_snippets),
                    generated_snippets=self._format_snippets(generated_snippets)
                )
        
        # Default prompt
        prompt = f"""You are an expert judge evaluating a question-answering system.

**Question:** {question}

**Gold Answer (Reference):**
{json.dumps(gold_answer, indent=2)}

**Gold Evidence:**
{self._format_snippets(gold_snippets)}

**Generated Answer:**
{json.dumps(generated_answer, indent=2)}

**Generated Evidence:**
{self._format_snippets(generated_snippets)}

**Your Task:**
Evaluate the generated answer compared to the gold answer on the following dimensions (0-5 scale):

1. **Correctness** (0-5): How factually correct is the generated answer compared to the gold answer?
   - 0: Completely wrong
   - 3: Partially correct
   - 5: Fully correct

2. **Faithfulness** (0-5): How well does the generated answer stay grounded in its cited evidence?
   - 0: Contains many unsupported claims
   - 3: Mostly supported by evidence
   - 5: All claims fully supported by cited evidence

3. **Relevance** (0-5): How relevant is the generated answer to the question?
   - 0: Completely irrelevant
   - 3: Partially relevant
   - 5: Fully relevant

4. **Context Precision** (0-5): How well does the generated answer use relevant evidence?
   - 0: Uses irrelevant evidence or misses key evidence
   - 3: Uses some relevant evidence
   - 5: Uses all relevant evidence precisely

**Error Tags** (select all that apply):
- wrong_entity: Referenced wrong entities
- wrong_filter: Applied wrong filters or conditions
- empty_results: Query returned no results when it should
- hallucination: Made up information not in evidence
- citation_mismatch: Citations don't support claims
- format_error: Response format issues
- incomplete: Missing information

**Response Format (JSON):**
{{
  "correctness": <0-5>,
  "faithfulness": <0-5>,
  "relevance": <0-5>,
  "context_precision": <0-5>,
  "explanations": ["<bullet point explanation>"],
  "error_tags": ["<tag>"]
}}

**JSON Response:**"""
        
        return prompt
    
    def _parse_judge_response(self, response_text: str) -> Dict[str, Any]:
        """Parse judge response JSON."""
        try:
            text = response_text.strip()
            
            # Remove markdown code blocks
            if text.startswith('```'):
                lines = text.split('\n')
                if lines[0].startswith('```'):
                    lines = lines[1:]
                if lines and lines[-1].strip() == '```':
                    lines = lines[:-1]
                text = '\n'.join(lines)
            
            # Find JSON
            start = text.find('{')
            end = text.rfind('}') + 1
            
            if start >= 0 and end > start:
                json_str = text[start:end]
                return json.loads(json_str)
            return None
        
        except Exception as e:
            logger.error(f"Judge response parse error: {e}")
            return None
    
    def evaluate_attribution(self,
                            generated_answer: Dict[str, Any],
                            snippets: List[Dict]) -> Dict[str, Any]:
        """Evaluate attribution quality of generated answer.
        
        Args:
            generated_answer: Generated answer dictionary
            snippets: Evidence snippets
        
        Returns:
            Dictionary with attribution metrics
        """
        result = {
            'num_claims': 0,
            'num_cited_claims': 0,
            'citation_precision': 0.0,
            'citation_coverage': 0.0,
            'unsupported_claim_rate': 0.0,
            'key_claim_coverage': 0.0,
            'supported_claims': 0,
            'partially_supported_claims': 0,
            'not_supported_claims': 0
        }
        
        try:
            claims = generated_answer.get('claims', [])
            evidence_table = generated_answer.get('evidence_table', [])
            
            result['num_claims'] = len(claims)
            
            if not claims:
                return result
            
            # Build mapping of claim_id to evidence
            claim_evidence_map = {}
            for entry in evidence_table:
                claim_id = entry.get('claim_id')
                evidence_items = entry.get('evidence_items', [])
                claim_evidence_map[claim_id] = evidence_items
            
            # Count cited claims
            cited_claims = 0
            for claim in claims:
                claim_id = claim.get('claim_id')
                if claim_id in claim_evidence_map and claim_evidence_map[claim_id]:
                    cited_claims += 1
            
            result['num_cited_claims'] = cited_claims
            result['citation_coverage'] = cited_claims / len(claims) if claims else 0.0
            
            # Check citation correctness for each cited claim
            supported = 0
            partially_supported = 0
            not_supported = 0
            
            for claim in claims:
                claim_id = claim.get('claim_id')
                claim_text = claim.get('claim_text', '')
                
                if claim_id not in claim_evidence_map or not claim_evidence_map[claim_id]:
                    not_supported += 1
                    continue
                
                # Check if cited snippets actually support the claim
                evidence_items = claim_evidence_map[claim_id]
                support_level = self._check_claim_support(claim_text, evidence_items, snippets)
                
                if support_level == 'fully_supported':
                    supported += 1
                elif support_level == 'partially_supported':
                    partially_supported += 1
                else:
                    not_supported += 1
            
            result['supported_claims'] = supported
            result['partially_supported_claims'] = partially_supported
            result['not_supported_claims'] = not_supported
            
            if cited_claims > 0:
                result['citation_precision'] = supported / cited_claims
            
            if claims:
                result['unsupported_claim_rate'] = not_supported / len(claims)
            
            # Key claim coverage (assume first claim is key claim)
            if claims:
                first_claim_id = claims[0].get('claim_id')
                result['key_claim_coverage'] = 1.0 if first_claim_id in claim_evidence_map else 0.0
        
        except Exception as e:
            logger.error(f"Attribution evaluation error: {e}")
        
        return result
    
    def _check_claim_support(self, 
                            claim_text: str, 
                            evidence_items: List[Dict],
                            snippets: List[Dict]) -> str:
        """Check if evidence items support a claim.
        
        Args:
            claim_text: Claim text
            evidence_items: List of evidence items
            snippets: All snippets
        
        Returns:
            'fully_supported' | 'partially_supported' | 'not_supported'
        """
        # Build snippet map
        snippet_map = {s['snippet_id']: s['snippet_text'] for s in snippets}
        
        # Get all cited snippet texts
        cited_texts = []
        for item in evidence_items:
            snippet_id = item.get('snippet_id')
            if snippet_id in snippet_map:
                cited_texts.append(snippet_map[snippet_id])
        
        if not cited_texts:
            return 'not_supported'
        
        # Simple heuristic: check if claim keywords appear in snippets
        claim_words = set(claim_text.lower().split())
        snippet_words = set(' '.join(cited_texts).lower().split())
        
        overlap = len(claim_words & snippet_words)
        ratio = overlap / len(claim_words) if claim_words else 0
        
        if ratio > 0.7:
            return 'fully_supported'
        elif ratio > 0.3:
            return 'partially_supported'
        else:
            return 'not_supported'
    
    def compute_overlap_metrics(self, gold_text: str, generated_text: str) -> Dict[str, float]:
        """Compute overlap metrics (BLEU, ROUGE).
        
        Args:
            gold_text: Gold answer text
            generated_text: Generated answer text
        
        Returns:
            Dictionary with overlap metrics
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
            reference = gold_text.split()
            candidate = generated_text.split()
            smoothing = SmoothingFunction().method1
            result['bleu'] = sentence_bleu([reference], candidate, smoothing_function=smoothing)
            
            # ROUGE scores
            rouge_scores = self.rouge_scorer.score(gold_text, generated_text)
            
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
            logger.error(f"Overlap metrics error: {e}")
        
        return result
    
    def compute_semantic_metrics(self, gold_text: str, generated_text: str) -> Dict[str, float]:
        """Compute semantic metrics (BERTScore, SentenceTransformer similarity).
        
        Args:
            gold_text: Gold answer text
            generated_text: Generated answer text
        
        Returns:
            Dictionary with semantic metrics
        """
        result = {
            'bertscore_precision': 0.0,
            'bertscore_recall': 0.0,
            'bertscore_f1': 0.0,
            'sentence_similarity': 0.0
        }
        
        if not gold_text or not generated_text:
            return result
        
        try:
            # BERTScore
            P, R, F1 = bert_score([generated_text], [gold_text], lang='en', verbose=False)
            result['bertscore_precision'] = float(P[0])
            result['bertscore_recall'] = float(R[0])
            result['bertscore_f1'] = float(F1[0])
            
            # SentenceTransformer cosine similarity
            embeddings = self.sentence_model.encode([gold_text, generated_text])
            similarity = np.dot(embeddings[0], embeddings[1]) / (
                np.linalg.norm(embeddings[0]) * np.linalg.norm(embeddings[1])
            )
            result['sentence_similarity'] = float(similarity)
        
        except Exception as e:
            logger.error(f"Semantic metrics error: {e}")
        
        return result
    
    def _format_snippets(self, snippets: List[Dict]) -> str:
        """Format snippets for prompt."""
        lines = []
        for snippet in snippets:
            snippet_id = snippet.get('snippet_id', 'S???')
            snippet_text = snippet.get('snippet_text', '')
            lines.append(f"[{snippet_id}] {snippet_text}")
        return "\n".join(lines)
