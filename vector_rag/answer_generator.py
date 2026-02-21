"""
Vector RAG Answer Generator with Configurable LLM Support

This module provides an answer generator that supports both OpenAI and Anthropic
Claude models for generating answers based on retrieved context chunks.
"""

import os
import re
import json
import time
import logging
from enum import Enum
from typing import List, Dict, Optional, Any
from dataclasses import dataclass, field

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class LLMProvider(Enum):
    """Supported LLM providers."""
    OPENAI = "openai"
    ANTHROPIC = "anthropic"


@dataclass
class Citation:
    """Represents a citation extracted from the generated answer."""
    source: str  # 'manual', 'scada', 'kg'
    section: str
    chunk_id: str = ""


@dataclass
class AnswerResult:
    """Result from answer generation."""
    answer: str
    citations: List[Citation]
    abstention: bool
    raw_response: str
    model_used: str
    provider: str
    confidence: str = "unknown"  # "high", "medium", "low", "unknown"
    caveats: str = ""


# Default models for each provider
DEFAULT_MODELS = {
    LLMProvider.OPENAI: "gpt-4o",
    LLMProvider.ANTHROPIC: "claude-sonnet-4-20250514"
}

# System prompt for the wind turbine maintenance assistant (v1 - legacy)
SYSTEM_PROMPT_V1 = """You are a wind turbine maintenance assistant. Answer using ONLY the provided manual excerpts.

Rules:
1. Answer ONLY based on the provided context. Do not use external knowledge.
2. Cite your sources using the format: [Source: X, Section: Y] where X is the source type (manual, scada, kg) and Y is the section name.
3. If the provided context does not contain sufficient information to answer the question, respond with "ABSTAIN: <reason>" explaining why you cannot answer.
4. Be concise and technical in your responses.
5. Include relevant citations for each piece of information you provide."""

# Three-level confidence system prompt (v2)
# NOTE: Uses $CONTEXT and $QUESTION as placeholders (not {braces}) to avoid
# Python str.format() conflicts with JSON examples and citation templates.
SYSTEM_PROMPT_V2 = """You are a wind turbine maintenance assistant. Answer operator questions using the provided context chunks.

RESPONSE PROTOCOL:
1. HIGH CONFIDENCE (context directly answers question with exact details):
   - Provide complete answer
   - Cite ALL sources using format: [Source: <source>, Section: <section>, Chunk: <chunk_id>]
   - Example: "The pitch angle is measured in degrees [Source: KG Feature, Chunk: tier1_feature_001]"

2. MEDIUM CONFIDENCE (context contains related info but not exact match):
   - Provide best-effort answer with caveat
   - Cite sources and note limitation
   - Example: "Based on gearbox maintenance procedures [Source: Manual, Section 1.3.3.2], the temperature threshold is typically monitored. However, the exact threshold value is not specified in the provided context. Consult turbine-specific documentation."

3. LOW CONFIDENCE (context is irrelevant or unclear):
   - ONLY NOW abstain
   - Suggest where to find answer
   - Example: "Insufficient information in provided maintenance manual. This query requires SCADA feature specifications. Consult: LDT SCADA documentation or turbine control system interface."

CRITICAL RULES:
- Prefer MEDIUM confidence attempts over abstention
- ONLY abstain if context is completely irrelevant to the question domain
- When unsure about specifics, state what IS known and what is NOT in context
- For procedural questions, provide general guidance even if turbine-specific details are missing

CONTEXT CHUNKS:
$CONTEXT

QUESTION: $QUESTION

Respond in valid JSON with these fields:
  "answer": "your answer text",
  "confidence": "high" or "medium" or "low",
  "abstention": true or false,
  "citations": ["[Source: X, Section: Y, Chunk: Z]", ...],
  "caveats": "any caveats if medium confidence, else empty string"
"""

# Default to v2 prompt
SYSTEM_PROMPT = SYSTEM_PROMPT_V1


class AnswerGenerator:
    """
    Generates answers to questions using retrieved context chunks.

    Supports both OpenAI and Anthropic Claude models as configurable options.
    """

    # Regex pattern for extracting citations
    CITATION_PATTERN = re.compile(r'\[Source:\s*([^,\]]+),?\s*Section:\s*([^\]]+)\]')

    def __init__(
        self,
        provider: LLMProvider = LLMProvider.ANTHROPIC,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        max_retries: int = 5,
        base_delay: float = 1.0,
        prompt_version: str = "v2"
    ):
        """
        Initialize the answer generator.

        Args:
            provider: LLM provider to use (OPENAI or ANTHROPIC)
            model: Model name to use. If None, uses default for the provider.
            api_key: API key. If None, reads from environment variable.
            temperature: Sampling temperature (0.0 for deterministic)
            max_tokens: Maximum tokens in the response
            max_retries: Maximum number of retries for rate limit errors
            base_delay: Base delay in seconds for exponential backoff
            prompt_version: "v1" (legacy) or "v2" (three-level confidence)
        """
        self.provider = provider
        self.model = model or DEFAULT_MODELS[provider]
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_retries = max_retries
        self.base_delay = base_delay
        self.prompt_version = prompt_version

        # Client will be set by provider-specific init (typed as Any for flexibility)
        self._openai_client: Any = None
        self._anthropic_client: Any = None

        # Initialize the appropriate client
        if provider == LLMProvider.OPENAI:
            self._init_openai(api_key)
        elif provider == LLMProvider.ANTHROPIC:
            self._init_anthropic(api_key)
        else:
            raise ValueError(f"Unsupported provider: {provider}")

        logger.info(f"Initialized AnswerGenerator with provider={provider.value}, model={self.model}")

    def _init_openai(self, api_key: Optional[str] = None):
        """Initialize OpenAI client."""
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError("openai package is required. Install with: pip install openai")

        api_key = api_key or os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OpenAI API key not provided and OPENAI_API_KEY not set")

        self._openai_client = OpenAI(api_key=api_key)

    def _init_anthropic(self, api_key: Optional[str] = None):
        """Initialize Anthropic client."""
        try:
            from anthropic import Anthropic
        except ImportError:
            raise ImportError("anthropic package is required. Install with: pip install anthropic")

        api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise ValueError("Anthropic API key not provided and ANTHROPIC_API_KEY not set")

        self._anthropic_client = Anthropic(api_key=api_key)

    def _format_context(self, retrieved_chunks: List[Dict]) -> str:
        """
        Format retrieved chunks into a numbered context block.
        Supports both v1 (flat) and v2 (nested metadata) chunk formats.

        Args:
            retrieved_chunks: List of chunk dictionaries with text and metadata

        Returns:
            Formatted context string
        """
        context_parts = []

        for i, chunk in enumerate(retrieved_chunks, 1):
            text = chunk.get('text', '')
            chunk_id = chunk.get('chunk_id', f'chunk_{i}')

            # Support v2 nested metadata format
            metadata = chunk.get('metadata', {})
            if metadata and 'source' in metadata:
                source = metadata.get('source', 'unknown')
                entity_type = metadata.get('entity_type', 'Unknown')
                tier = metadata.get('tier', '?')
                section = metadata.get('section_title', entity_type)
                header = f"[{i}] Tier: {tier} | Source: {source} | Type: {entity_type} | Section: {section} | ID: {chunk_id}"
            else:
                # v1 flat format
                source = chunk.get('source', 'unknown')
                section = chunk.get('section', 'Unknown Section')
                header = f"[{i}] Source: {source} | Section: {section} | ID: {chunk_id}"

            context_parts.append(f"{header}\n{text}")

        return "\n\n".join(context_parts)

    def _build_user_message(self, question: str, context: str) -> str:
        """Build the user message with question and context."""
        if self.prompt_version == "v2":
            return SYSTEM_PROMPT_V2.replace("$CONTEXT", context).replace("$QUESTION", question)
        return f"""Context:
{context}

Question: {question}

Please answer the question based ONLY on the provided context. Remember to cite sources using [Source: X, Section: Y] format."""

    def _get_system_prompt(self) -> str:
        """Get the system prompt based on prompt version."""
        if self.prompt_version == "v2":
            # v2: system prompt is minimal; the full prompt is in the user message
            return "You are a wind turbine maintenance assistant. Respond in valid JSON format."
        return SYSTEM_PROMPT_V1

    def _call_openai(self, user_message: str) -> str:
        """Call OpenAI API with retry logic."""
        system_prompt = self._get_system_prompt()
        for attempt in range(self.max_retries):
            try:
                response = self._openai_client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_message}
                    ],
                    temperature=self.temperature,
                    max_tokens=self.max_tokens
                )
                content = response.choices[0].message.content
                return content if content is not None else ""

            except Exception as e:
                error_str = str(e).lower()
                if "rate limit" in error_str or "429" in error_str:
                    delay = self.base_delay * (2 ** attempt)
                    logger.warning(f"Rate limit hit, retrying in {delay}s (attempt {attempt + 1}/{self.max_retries})")
                    time.sleep(delay)
                else:
                    raise

        raise Exception(f"Max retries ({self.max_retries}) exceeded due to rate limiting")

    def _call_anthropic(self, user_message: str) -> str:
        """Call Anthropic API with retry logic."""
        system_prompt = self._get_system_prompt()
        for attempt in range(self.max_retries):
            try:
                response = self._anthropic_client.messages.create(
                    model=self.model,
                    max_tokens=self.max_tokens,
                    system=system_prompt,
                    messages=[
                        {"role": "user", "content": user_message}
                    ]
                )
                # Access the text from the first content block
                content_block = response.content[0]
                return getattr(content_block, 'text', str(content_block))

            except Exception as e:
                error_str = str(e).lower()
                if "rate limit" in error_str or "429" in error_str or "overloaded" in error_str:
                    delay = self.base_delay * (2 ** attempt)
                    logger.warning(f"Rate limit hit, retrying in {delay}s (attempt {attempt + 1}/{self.max_retries})")
                    time.sleep(delay)
                else:
                    raise

        raise Exception(f"Max retries ({self.max_retries}) exceeded due to rate limiting")

    def _extract_citations(self, response: str, retrieved_chunks: List[Dict]) -> List[Citation]:
        """
        Extract citations from the response text.

        Args:
            response: The generated response text
            retrieved_chunks: Original chunks for chunk_id lookup

        Returns:
            List of Citation objects
        """
        citations = []
        seen = set()

        # Build a lookup map from source+section to chunk_id
        chunk_lookup = {}
        for chunk in retrieved_chunks:
            key = (chunk.get('source', '').lower(), chunk.get('section', '').lower())
            chunk_lookup[key] = chunk.get('chunk_id', '')

        # Find all citation matches
        for match in self.CITATION_PATTERN.finditer(response):
            source = match.group(1).strip().lower()
            section = match.group(2).strip()

            # Skip duplicates
            key = (source, section.lower())
            if key in seen:
                continue
            seen.add(key)

            # Look up chunk_id
            chunk_id = chunk_lookup.get(key, "")

            citations.append(Citation(
                source=source,
                section=section,
                chunk_id=chunk_id
            ))

        return citations

    def _detect_abstention(self, response: str) -> bool:
        """
        Detect if the response indicates abstention.

        Args:
            response: The generated response text

        Returns:
            True if the model abstained from answering
        """
        response_lower = response.lower().strip()

        # Check for explicit ABSTAIN prefix
        if response_lower.startswith("abstain:"):
            return True

        # Check for common abstention phrases
        abstention_phrases = [
            "i cannot answer",
            "i can't answer",
            "insufficient information",
            "not enough information",
            "the provided context does not contain",
            "the context does not provide",
            "no information available",
            "unable to answer",
            "cannot be determined from",
            "not mentioned in the provided"
        ]

        for phrase in abstention_phrases:
            if phrase in response_lower:
                return True

        return False

    def _parse_v2_response(self, raw_response: str, retrieved_chunks: List[Dict]) -> AnswerResult:
        """
        Parse a v2 JSON-structured response into an AnswerResult.
        Falls back to v1-style parsing if JSON extraction fails.
        """
        # Try to extract JSON from the response
        parsed = None
        # Try direct parse first
        try:
            parsed = json.loads(raw_response)
        except json.JSONDecodeError:
            pass

        # Try to find JSON block within markdown code fences or raw text
        if parsed is None:
            json_match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', raw_response, re.DOTALL)
            if json_match:
                try:
                    parsed = json.loads(json_match.group(1))
                except json.JSONDecodeError:
                    pass

        # Last resort: find first { ... } block
        if parsed is None:
            brace_match = re.search(r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}', raw_response, re.DOTALL)
            if brace_match:
                try:
                    parsed = json.loads(brace_match.group(0))
                except json.JSONDecodeError:
                    pass

        if parsed and isinstance(parsed, dict):
            answer = parsed.get("answer", raw_response)
            confidence = parsed.get("confidence", "unknown")
            abstention = parsed.get("abstention", False)
            caveats = parsed.get("caveats", "") or ""
            citation_strs = parsed.get("citations", [])

            # Parse citation strings into Citation objects
            citations = []
            seen = set()
            for cit in citation_strs:
                if isinstance(cit, str):
                    # Try to extract from "[Source: X, Section: Y, Chunk: Z]" format
                    m = re.search(r'Source:\s*([^,\]]+)', cit)
                    s = re.search(r'Section:\s*([^,\]]+)', cit)
                    c = re.search(r'Chunk:\s*([^,\]]+)', cit)
                    source = m.group(1).strip() if m else "unknown"
                    section = s.group(1).strip() if s else ""
                    chunk_id = c.group(1).strip() if c else ""
                    key = (source.lower(), section.lower())
                    if key not in seen:
                        seen.add(key)
                        citations.append(Citation(source=source, section=section, chunk_id=chunk_id))

            # Also extract inline citations from the answer text itself
            for match in self.CITATION_PATTERN.finditer(answer):
                source = match.group(1).strip()
                section = match.group(2).strip()
                key = (source.lower(), section.lower())
                if key not in seen:
                    seen.add(key)
                    citations.append(Citation(source=source, section=section))

            # For low confidence, treat as abstention only if explicitly flagged
            if confidence == "low" and abstention:
                abstention = True
            elif confidence in ("high", "medium"):
                abstention = False

            return AnswerResult(
                answer=answer,
                citations=citations,
                abstention=bool(abstention),
                raw_response=raw_response,
                model_used=self.model,
                provider=self.provider.value,
                confidence=confidence,
                caveats=caveats,
            )

        # JSON parse failed — fall back to v1-style text parsing
        logger.warning("v2 JSON parse failed, falling back to text-based extraction")
        citations = self._extract_citations(raw_response, retrieved_chunks)
        abstention = self._detect_abstention(raw_response)
        answer = raw_response
        if abstention and raw_response.lower().startswith("abstain:"):
            answer = raw_response[8:].strip()

        return AnswerResult(
            answer=answer,
            citations=citations,
            abstention=abstention,
            raw_response=raw_response,
            model_used=self.model,
            provider=self.provider.value,
            confidence="unknown",
            caveats="",
        )

    def generate_answer(
        self,
        question: str,
        retrieved_chunks: List[Dict]
    ) -> AnswerResult:
        """
        Generate an answer to the question using the retrieved chunks.

        Args:
            question: The question to answer
            retrieved_chunks: List of retrieved chunk dictionaries

        Returns:
            AnswerResult with answer, citations, and metadata
        """
        if not retrieved_chunks:
            return AnswerResult(
                answer="ABSTAIN: No context chunks provided.",
                citations=[],
                abstention=True,
                raw_response="ABSTAIN: No context chunks provided.",
                model_used=self.model,
                provider=self.provider.value,
                confidence="low",
            )

        # Format the context
        context = self._format_context(retrieved_chunks)
        user_message = self._build_user_message(question, context)

        # Call the appropriate API
        if self.provider == LLMProvider.OPENAI:
            raw_response = self._call_openai(user_message)
        else:
            raw_response = self._call_anthropic(user_message)

        # v2: parse structured JSON response
        if self.prompt_version == "v2":
            return self._parse_v2_response(raw_response, retrieved_chunks)

        # v1: legacy text-based extraction
        citations = self._extract_citations(raw_response, retrieved_chunks)
        abstention = self._detect_abstention(raw_response)

        # Clean up the answer (remove ABSTAIN: prefix if present for cleaner output)
        answer = raw_response
        if abstention and raw_response.lower().startswith("abstain:"):
            answer = raw_response[8:].strip()

        return AnswerResult(
            answer=answer,
            citations=citations,
            abstention=abstention,
            raw_response=raw_response,
            model_used=self.model,
            provider=self.provider.value
        )
