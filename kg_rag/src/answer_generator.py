"""Answer generation module with hard grounding and explicit provenance."""
import json
import logging
from typing import Dict, Any, List
from .llm_client import LLMClient

logger = logging.getLogger(__name__)


class AnswerGenerator:
    """Generate grounded answers from evidence snippets using LLM."""
    
    def __init__(self,
                 client: LLMClient,
                 model: str = "gpt-4",
                 prompt_template: str = None,
                 temperature: float = 0.0):
        """Initialize answer generator.
        
        Args:
            client: OpenAI LLM client
            model: LLM model to use (e.g., 'gpt-4', 'gpt-4-turbo', 'gpt-3.5-turbo')
            prompt_template: Path to prompt template file
            temperature: LLM temperature (0 for deterministic)
        """
        self.client = client
        self.model = model
        self.prompt_template = prompt_template
        self.temperature = temperature
    
    def generate_answer(self, 
                       question: str, 
                       snippets: List[Dict[str, Any]],
                       execution_status: str = 'OK') -> Dict[str, Any]:
        """Generate answer from question and evidence snippets.
        
        Args:
            question: Natural language question
            snippets: List of evidence snippets from result parser
            execution_status: Status of query execution ('OK', 'EMPTY', 'ERROR')
        
        Returns:
            Dictionary with answer structure:
                - answer: Natural language answer or abstention token
                - claims: List of atomic claims
                - evidence_table: List of evidence rows
                - abstention: Abstention information
                - used_sources_summary: Summary of sources used
        """
        result = {
            'answer': '',
            'claims': [],
            'evidence_table': [],
            'abstention': {
                'is_abstained': False,
                'reason': None,
                'what_is_missing': []
            },
            'used_sources_summary': {
                'kg_used': False,
                'vector_used': False,
                'kg_artifacts': []
            },
            'raw_response': '',
            'parse_error': None
        }
        
        # Handle execution errors
        if execution_status == 'ERROR':
            result['abstention']['is_abstained'] = True
            result['abstention']['reason'] = 'EXECUTION_FAILED'
            result['answer'] = '[ABSTAIN: Query execution failed]'
            return result
        
        # Handle completely empty results
        if not snippets:
            result['abstention']['is_abstained'] = True
            result['abstention']['reason'] = 'EMPTY_RESULT'
            result['answer'] = '[ABSTAIN: No data found]'
            return result
        
        # Check if snippets contain only null/empty values
        if self._snippets_are_empty(snippets):
            result['abstention']['is_abstained'] = True
            result['abstention']['reason'] = 'EMPTY_CONTEXT'
            result['answer'] = '[ABSTAIN: Context contains no relevant information]'
            return result
        
        try:
            # Build prompt
            prompt = self._build_prompt(question, snippets)
            
            # Call LLM
            logger.debug(f"Generating answer for question: {question[:100]}...")
            response = self.client.chat_llm(
                messages=[{"role": "user", "content": prompt}],
                llm_name=self.model,
                temperature=self.temperature,
                max_tokens=2000
            )
            
            result['raw_response'] = response.content
            
            # Parse JSON response
            answer_json = self._parse_response(response.content)
            
            if answer_json:
                result.update(answer_json)
                
                # Set KG usage
                result['used_sources_summary']['kg_used'] = len(snippets) > 0
                
                # Extract KG artifacts
                result['used_sources_summary']['kg_artifacts'] = self._extract_kg_artifacts(
                    answer_json.get('evidence_table', [])
                )
            else:
                result['parse_error'] = 'Failed to parse JSON response'
                result['abstention']['is_abstained'] = True
                result['abstention']['reason'] = 'INSUFFICIENT_CONTEXT'
                result['answer'] = '[ABSTAIN: Failed to generate answer]'
            
        except Exception as e:
            logger.error(f"Error generating answer: {e}")
            result['parse_error'] = str(e)
            result['abstention']['is_abstained'] = True
            result['abstention']['reason'] = 'INSUFFICIENT_CONTEXT'
            result['answer'] = f'[ABSTAIN: Error - {str(e)}]'
        
        return result
    
    def _build_prompt(self, question: str, snippets: List[Dict[str, Any]]) -> str:
        """Build prompt for answer generation.
        
        Args:
            question: Natural language question
            snippets: List of evidence snippets
        
        Returns:
            Prompt string
        """
        # If template provided, use it
        if self.prompt_template:
            with open(self.prompt_template, 'r') as f:
                template = f.read()
                return template.format(
                    question=question,
                    context=self._format_snippets(snippets)
                )
        
        # Default prompt
        prompt = f"""You are a precise question-answering system. Answer the question using ONLY the provided evidence snippets.

**Question:** {question}

**Evidence Snippets:**
{self._format_snippets(snippets)}

**Instructions:**
1. Answer the question using ONLY information from the evidence snippets above
2. Every claim in your answer MUST cite at least one snippet using its snippet_id
3. Do NOT use any external knowledge or make inferences beyond what is explicitly stated
4. If the evidence is insufficient, conflicting, or missing, you MUST abstain
5. Return your answer as a JSON object with the following structure:

{{
  "answer": "<concise natural language answer OR abstention token like [ABSTAIN: INSUFFICIENT_CONTEXT]>",
  "claims": [
    {{
      "claim_id": "C001",
      "claim_text": "<atomic, checkable claim>"
    }}
  ],
  "evidence_table": [
    {{
      "claim_id": "C001",
      "claim_text": "<same as above>",
      "evidence_items": [
        {{
          "source_type": "KG",
          "snippet_id": "S001",
          "quote": "<exact quote from snippet, max 30 words>",
          "node_ids": [<list of node IDs if available>],
          "rel_ids": [<list of relationship IDs if available>],
          "kg_path": "<optional: A -[REL]-> B format>",
          "confidence_note": "fully supported | partially supported | conflicting context"
        }}
      ]
    }}
  ],
  "abstention": {{
    "is_abstained": false,
    "reason": null,
    "what_is_missing": []
  }}
}}

**JSON Response:**"""
        
        return prompt
    
    def _format_snippets(self, snippets: List[Dict[str, Any]]) -> str:
        """Format snippets for prompt.
        
        Args:
            snippets: List of snippets
        
        Returns:
            Formatted snippets string
        """
        lines = []
        for snippet in snippets:
            snippet_id = snippet.get('snippet_id', 'S???')
            snippet_text = snippet.get('snippet_text', '')
            lines.append(f"[{snippet_id}] {snippet_text}")
        return "\n".join(lines)
    
    def _parse_response(self, response_text: str) -> Dict[str, Any]:
        """Parse JSON response from LLM.
        
        Args:
            response_text: LLM response text
        
        Returns:
            Parsed JSON dictionary or None if parsing fails
        """
        try:
            # Try to extract JSON from response
            # Sometimes LLM wraps JSON in markdown code blocks
            text = response_text.strip()
            
            # Remove markdown code blocks
            if text.startswith('```'):
                lines = text.split('\n')
                if lines[0].startswith('```'):
                    lines = lines[1:]
                if lines and lines[-1].strip() == '```':
                    lines = lines[:-1]
                text = '\n'.join(lines)
            
            # Find JSON object
            start = text.find('{')
            end = text.rfind('}') + 1
            
            if start >= 0 and end > start:
                json_str = text[start:end]
                answer_json = json.loads(json_str)
                return answer_json
            else:
                logger.error("No JSON object found in response")
                return None
        
        except json.JSONDecodeError as e:
            logger.error(f"JSON decode error: {e}")
            return None
        except Exception as e:
            logger.error(f"Error parsing response: {e}")
            return None
    
    def _extract_kg_artifacts(self, evidence_table: List[Dict]) -> List[str]:
        """Extract KG artifacts from evidence table.
        
        Args:
            evidence_table: Evidence table from answer
        
        Returns:
            List of KG artifacts (paths, key node IDs)
        """
        artifacts = []
        
        for entry in evidence_table:
            for item in entry.get('evidence_items', []):
                # Add KG path if present
                if item.get('kg_path'):
                    artifacts.append(item['kg_path'])
                
                # Add node IDs if present
                if item.get('node_ids'):
                    for node_id in item['node_ids'][:3]:  # Limit to first 3
                        artifacts.append(f"Node:{node_id}")
        
        return list(set(artifacts))[:10]  # Return up to 10 unique artifacts
    
    def _snippets_are_empty(self, snippets: List[Dict[str, Any]]) -> bool:
        """Check if all snippets contain only null/empty values.
        
        Args:
            snippets: List of snippets
        
        Returns:
            True if all snippets are effectively empty
        """
        if not snippets:
            return True
        
        # Keywords that indicate empty or null content
        empty_indicators = ['null', '[]', '{}', '(no properties)', 'none']
        
        for snippet in snippets:
            snippet_text = snippet.get('snippet_text', '').lower()
            
            # Check if snippet has any meaningful content
            # Remove common empty indicators and check if anything remains
            meaningful_content = snippet_text
            for indicator in empty_indicators:
                meaningful_content = meaningful_content.replace(indicator, '')
            
            # Remove whitespace, punctuation, and common structural elements
            import re
            meaningful_content = re.sub(r'[\s\n\r\t:=,\[\]\{\}\(\)]', '', meaningful_content)
            meaningful_content = re.sub(r'node|relationship|path|id=\d+', '', meaningful_content, flags=re.IGNORECASE)
            
            # If any snippet has meaningful remaining content, not all are empty
            if len(meaningful_content) > 20:  # Threshold for meaningful content
                return False
        
        return True
