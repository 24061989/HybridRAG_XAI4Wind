"""OpenAI LLM client wrapper."""

import json
import logging
from typing import Any, Dict, List, Optional

from openai import OpenAI

from ..config import LLMConfig

logger = logging.getLogger(__name__)


class LLMClient:
    """Wrapper for OpenAI API interactions."""
    
    def __init__(self, config: LLMConfig):
        """Initialize LLM client.
        
        Args:
            config: LLM configuration with API key and model settings.
        """
        self.config = config
        self.client = OpenAI(api_key=config.api_key)
        self.model = config.model
        self.temperature = config.temperature
        self.max_tokens = config.max_tokens
    
    def complete(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        """Send a completion request to the LLM.
        
        Args:
            prompt: User prompt text.
            system_prompt: Optional system prompt.
            
        Returns:
            LLM response text.
        """
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        
        logger.debug(f"LLM request - model: {self.model}, prompt length: {len(prompt)}")
        
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens
        )
        
        result = response.choices[0].message.content or ""
        logger.debug(f"LLM response length: {len(result)}")
        return result
    
    def complete_json(self, prompt: str, system_prompt: Optional[str] = None) -> Dict[str, Any]:
        """Send a completion request expecting JSON response.
        
        Args:
            prompt: User prompt text.
            system_prompt: Optional system prompt.
            
        Returns:
            Parsed JSON response as dictionary.
        """
        response_text = self.complete(prompt, system_prompt)
        
        # Extract JSON from response (handle markdown code blocks)
        text = response_text.strip()
        if text.startswith("```json"):
            text = text[7:]
        elif text.startswith("```"):
            text = text[3:]
        if text.endswith("```"):
            text = text[:-3]
        text = text.strip()
        
        try:
            return json.loads(text)
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse JSON response: {e}")
            logger.debug(f"Raw response: {response_text}")
            # Return empty dict on parse failure
            return {"error": "JSON parse failed", "raw": response_text}
