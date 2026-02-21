"""Cypher generation module with schema-aware generation and guardrails."""
import re
import logging
from typing import Dict, Any, Optional
from .llm_client import LLMClient

logger = logging.getLogger(__name__)


class CypherGenerator:
    """Generate Cypher queries from natural language using LLM."""
    
    # Read-only keywords that are allowed
    ALLOWED_KEYWORDS = {'MATCH', 'WHERE', 'RETURN', 'WITH', 'ORDER', 'BY', 'LIMIT', 'SKIP', 
                        'OPTIONAL', 'UNION', 'UNWIND', 'AS', 'DISTINCT', 'COUNT', 'COLLECT',
                        'AND', 'OR', 'NOT', 'IN', 'CONTAINS', 'STARTS', 'ENDS', 'IS', 'NULL'}
    
    # Blocked keywords (write operations)
    BLOCKED_KEYWORDS = {'CREATE', 'MERGE', 'DELETE', 'SET', 'REMOVE', 'DROP', 'DETACH'}
    
    # Blocked CALL procedures
    BLOCKED_CALLS = ['apoc.', 'db.', 'dbms.']
    
    def __init__(self, 
                 client: LLMClient,
                 model: str = "gpt-4",
                 prompt_template: str = None,
                 default_limit: int = 50,
                 enforce_limit: bool = True,
                 temperature: float = 0.0):
        """Initialize Cypher generator.
        
        Args:
            client: OpenAI LLM client
            model: LLM model to use (e.g., 'gpt-4', 'gpt-4-turbo', 'gpt-3.5-turbo')
            prompt_template: Path to prompt template file
            default_limit: Default LIMIT value to enforce
            enforce_limit: Whether to enforce LIMIT clause
            temperature: LLM temperature (0 for deterministic)
        """
        self.client = client
        self.model = model
        self.prompt_template = prompt_template
        self.default_limit = default_limit
        self.enforce_limit = enforce_limit
        self.temperature = temperature
        self.schema = None
    
    def set_schema(self, schema: Dict[str, Any]):
        """Set Neo4j schema for generation.
        
        Args:
            schema: Schema dictionary from Neo4jExecutor.fetch_schema()
        """
        self.schema = schema
        logger.info("Schema set for Cypher generation")
    
    def generate(self, question: str) -> Dict[str, Any]:
        """Generate Cypher query from natural language question.
        
        Args:
            question: Natural language question
        
        Returns:
            Dictionary with:
                - cypher: Generated Cypher query
                - status: 'OK' | 'ERROR'
                - error_message: Error message if status is ERROR
                - guardrail_violations: List of guardrail violations
        """
        result = {
            'cypher': '',
            'status': 'ERROR',
            'error_message': None,
            'guardrail_violations': []
        }
        
        try:
            # Build prompt
            prompt = self._build_prompt(question)
            
            # Call LLM
            logger.debug(f"Generating Cypher for question: {question[:100]}...")
            response = self.client.chat_llm(
                messages=[{"role": "user", "content": prompt}],
                llm_name=self.model,
                temperature=self.temperature,
                max_tokens=2000
            )
            
            # Extract Cypher from response
            cypher = self._extract_cypher(response.content)
            
            # Apply guardrails
            violations = self._check_guardrails(cypher)
            result['guardrail_violations'] = violations
            
            if violations:
                result['status'] = 'ERROR'
                result['error_message'] = f"Guardrail violations: {', '.join(violations)}"
                result['cypher'] = cypher  # Still return the cypher for inspection
                logger.warning(f"Guardrail violations: {violations}")
                return result
            
            # Enforce LIMIT if needed
            if self.enforce_limit:
                cypher = self._enforce_limit(cypher)
            
            result['cypher'] = cypher
            result['status'] = 'OK'
            logger.debug(f"Generated Cypher: {cypher}")
            
        except Exception as e:
            result['status'] = 'ERROR'
            result['error_message'] = str(e)
            logger.error(f"Error generating Cypher: {e}")
        
        return result
    
    def _build_prompt(self, question: str) -> str:
        """Build prompt for Cypher generation.
        
        Args:
            question: Natural language question
        
        Returns:
            Prompt string
        """
        # If template provided, use it
        if self.prompt_template:
            with open(self.prompt_template, 'r') as f:
                template = f.read()
                return template.format(
                    question=question,
                    schema=self._format_schema(),
                    limit=self.default_limit
                )
        
        # Default prompt
        prompt = f"""You are a Neo4j Cypher expert. Generate a Cypher query to answer the following question.

**Database Schema:**
{self._format_schema()}

**Question:** {question}

**Instructions:**
- Generate ONLY a valid Cypher query
- Use ONLY read operations (MATCH, WHERE, RETURN, etc.)
- Do NOT use CREATE, MERGE, DELETE, SET, or other write operations
- Always include a LIMIT clause (default: {self.default_limit})
- Use proper variable names and relationships from the schema
- Return the raw Cypher query without any explanation or markdown

**Cypher Query:**"""
        
        return prompt
    
    def _format_schema(self) -> str:
        """Format schema for prompt.
        
        Returns:
            Formatted schema string
        """
        if not self.schema:
            return "(Schema not available)"
        
        lines = []
        
        # Node labels
        if self.schema.get('node_labels'):
            lines.append("Node Labels:")
            for label in self.schema['node_labels']:
                props = self.schema.get('properties', {}).get(label, [])
                props_str = ", ".join(props[:10])  # Limit to first 10 properties
                if len(props) > 10:
                    props_str += ", ..."
                lines.append(f"  - {label} (properties: {props_str})")
        
        # Relationship types
        if self.schema.get('relationship_types'):
            lines.append("\nRelationship Types:")
            for rel_type in self.schema['relationship_types']:
                props = self.schema.get('properties', {}).get(rel_type, [])
                props_str = ", ".join(props[:5]) if props else "none"
                lines.append(f"  - {rel_type} (properties: {props_str})")
        
        return "\n".join(lines)
    
    def _extract_cypher(self, response_text: str) -> str:
        """Extract Cypher query from LLM response.
        
        Args:
            response_text: LLM response text
        
        Returns:
            Extracted Cypher query
        """
        # Remove markdown code blocks if present
        cypher = response_text.strip()
        
        # Remove ```cypher or ``` blocks
        if cypher.startswith('```'):
            lines = cypher.split('\n')
            # Remove first and last lines if they are ```
            if lines[0].startswith('```'):
                lines = lines[1:]
            if lines and lines[-1].strip() == '```':
                lines = lines[:-1]
            cypher = '\n'.join(lines)
        
        cypher = cypher.strip()
        
        # If multiple statements, take the first one
        if ';' in cypher:
            cypher = cypher.split(';')[0].strip()
        
        return cypher
    
    def _check_guardrails(self, cypher: str) -> list:
        """Check Cypher query against guardrails.
        
        Args:
            cypher: Cypher query
        
        Returns:
            List of violations (empty if no violations)
        """
        violations = []
        
        if not cypher:
            return violations
        
        cypher_upper = cypher.upper()
        
        # Check for blocked keywords
        for keyword in self.BLOCKED_KEYWORDS:
            if re.search(r'\b' + keyword + r'\b', cypher_upper):
                violations.append(f"Blocked keyword: {keyword}")
        
        # Check for blocked CALL procedures
        for blocked_call in self.BLOCKED_CALLS:
            if blocked_call.upper() in cypher_upper:
                violations.append(f"Blocked CALL procedure: {blocked_call}")
        
        # Check for LOAD CSV
        if 'LOAD CSV' in cypher_upper:
            violations.append("Blocked operation: LOAD CSV")
        
        # Check for unrestricted cartesian products (heuristic)
        # Count MATCH clauses and WHERE clauses
        match_count = len(re.findall(r'\bMATCH\b', cypher_upper))
        where_count = len(re.findall(r'\bWHERE\b', cypher_upper))
        
        if match_count > 1 and where_count == 0:
            violations.append("Potential unrestricted cartesian product (multiple MATCH without WHERE)")
        
        return violations
    
    def _enforce_limit(self, cypher: str) -> str:
        """Enforce LIMIT clause in Cypher query.
        
        Args:
            cypher: Cypher query
        
        Returns:
            Cypher query with LIMIT enforced
        """
        cypher_upper = cypher.upper()
        
        # Check if LIMIT already exists
        if 'LIMIT' in cypher_upper:
            return cypher
        
        # Add LIMIT at the end
        cypher = cypher.strip().rstrip(';')
        cypher = f"{cypher} LIMIT {self.default_limit}"
        
        return cypher
