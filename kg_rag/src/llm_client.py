"""OpenAI LLM client wrapper with retry logic and error handling."""
import os
import time
import logging
from typing import List, Dict, Any, Optional
from openai import OpenAI, APIError, RateLimitError, APIConnectionError, APITimeoutError

logger = logging.getLogger(__name__)


class LLMClient:
    """Wrapper around OpenAI API with retry logic and error handling."""
    
    def __init__(self, 
                 api_key: Optional[str] = None,
                 max_retries: int = 3,
                 retry_delay: float = 1.0,
                 timeout: float = 60.0):
        """Initialize the LLM client.
        
        Args:
            api_key: OpenAI API key. If None, uses OPENAI_API_KEY env var.
            max_retries: Maximum number of retries for failed requests.
            retry_delay: Initial delay between retries (exponential backoff).
            timeout: Request timeout in seconds.
        """
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError(
                "OpenAI API key not found. Set OPENAI_API_KEY environment variable "
                "or pass api_key parameter."
            )
        
        self.client = OpenAI(api_key=self.api_key, timeout=timeout)
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        
        logger.info("OpenAI LLM client initialized")
    
    def chat(self,
             messages: List[Dict[str, str]],
             model: str = "gpt-4",
             temperature: float = 0.0,
             max_tokens: Optional[int] = None,
             **kwargs) -> str:
        """Send a chat completion request.
        
        Args:
            messages: List of message dicts with 'role' and 'content'.
            model: Model name (e.g., 'gpt-4', 'gpt-4-turbo', 'gpt-3.5-turbo').
            temperature: Sampling temperature (0.0 for deterministic).
            max_tokens: Maximum tokens in response.
            **kwargs: Additional parameters passed to the API.
        
        Returns:
            The assistant's response content as a string.
        
        Raises:
            Exception: If all retries fail.
        """
        last_error = None
        
        for attempt in range(self.max_retries):
            try:
                logger.debug(f"LLM request attempt {attempt + 1}/{self.max_retries}")
                
                request_params = {
                    "model": model,
                    "messages": messages,
                    "temperature": temperature,
                }
                
                if max_tokens:
                    request_params["max_tokens"] = max_tokens
                
                request_params.update(kwargs)
                
                response = self.client.chat.completions.create(**request_params)
                
                content = response.choices[0].message.content
                
                # Log token usage
                if hasattr(response, 'usage') and response.usage:
                    logger.debug(
                        f"Token usage - Prompt: {response.usage.prompt_tokens}, "
                        f"Completion: {response.usage.completion_tokens}, "
                        f"Total: {response.usage.total_tokens}"
                    )
                
                return content
                
            except RateLimitError as e:
                last_error = e
                delay = self.retry_delay * (2 ** attempt)
                logger.warning(f"Rate limit hit. Retrying in {delay}s... Error: {e}")
                time.sleep(delay)
                
            except APITimeoutError as e:
                last_error = e
                delay = self.retry_delay * (2 ** attempt)
                logger.warning(f"Request timeout. Retrying in {delay}s... Error: {e}")
                time.sleep(delay)
                
            except APIConnectionError as e:
                last_error = e
                delay = self.retry_delay * (2 ** attempt)
                logger.warning(f"Connection error. Retrying in {delay}s... Error: {e}")
                time.sleep(delay)
                
            except APIError as e:
                last_error = e
                if e.status_code and e.status_code >= 500:
                    # Server error, retry
                    delay = self.retry_delay * (2 ** attempt)
                    logger.warning(f"Server error. Retrying in {delay}s... Error: {e}")
                    time.sleep(delay)
                else:
                    # Client error, don't retry
                    logger.error(f"API error (not retrying): {e}")
                    raise
        
        # All retries exhausted
        logger.error(f"All {self.max_retries} retries failed. Last error: {last_error}")
        raise last_error
    
    def chat_llm(self,
                 messages: List[Dict[str, str]],
                 llm_name: str = "gpt-4",
                 temperature: float = 0.0,
                 max_tokens: Optional[int] = None,
                 **kwargs) -> 'LLMResponse':
        """Compatibility method matching previous Abacus.AI API interface.
        
        Args:
            messages: List of message dicts with 'role' and 'content'.
            llm_name: Model name (e.g., 'gpt-4', 'gpt-4-turbo', 'gpt-3.5-turbo').
            temperature: Sampling temperature.
            max_tokens: Maximum tokens in response.
            **kwargs: Additional parameters.
        
        Returns:
            LLMResponse object with 'content' attribute.
        """
        content = self.chat(
            messages=messages,
            model=llm_name,
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs
        )
        return LLMResponse(content=content)


class LLMResponse:
    """Simple response wrapper for compatibility with previous API."""
    
    def __init__(self, content: str):
        self.content = content
    
    def __repr__(self):
        return f"LLMResponse(content={self.content[:50]}...)"


def get_llm_client(api_key: Optional[str] = None) -> LLMClient:
    """Factory function to get an LLM client instance.
    
    Args:
        api_key: OpenAI API key. If None, uses OPENAI_API_KEY env var.
    
    Returns:
        Configured LLMClient instance.
    """
    return LLMClient(api_key=api_key)
