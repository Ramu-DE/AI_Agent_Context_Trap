"""OpenAI provider implementation."""

import time
import logging
from typing import Dict, Any, List, Optional
from datetime import datetime

try:
    import openai
    from openai import OpenAI, AsyncOpenAI
except ImportError:
    openai = None
    OpenAI = None
    AsyncOpenAI = None

from .llm_interface import (
    LLMInterface, LLMProvider, LLMRequest, LLMResponse, 
    RateLimitError, AuthenticationError, LLMProviderFactory
)
from .usage_tracker import get_usage_tracker

logger = logging.getLogger(__name__)


class OpenAIProvider(LLMInterface):
    """OpenAI API provider implementation."""
    
    # Model pricing per 1K tokens (input, output)
    MODEL_PRICING = {
        "gpt-4": (0.03, 0.06),
        "gpt-4-32k": (0.06, 0.12),
        "gpt-4-turbo": (0.01, 0.03),
        "gpt-4o": (0.005, 0.015),
        "gpt-4o-mini": (0.00015, 0.0006),
        "gpt-3.5-turbo": (0.0015, 0.002),
        "gpt-3.5-turbo-16k": (0.003, 0.004),
    }
    
    def __init__(self, provider: LLMProvider, config: Dict[str, Any]):
        """Initialize OpenAI provider.
        
        Args:
            provider: Provider type (should be OPENAI)
            config: Configuration containing api_key and optional organization
        """
        super().__init__(provider, config)
        
        if openai is None:
            raise ImportError("OpenAI package not installed. Run: pip install openai")
        
        self.api_key = config.get("api_key")
        self.organization = config.get("organization")
        
        if not self.api_key:
            raise ValueError("OpenAI API key is required")
        
        # Initialize clients
        self.client = OpenAI(
            api_key=self.api_key,
            organization=self.organization
        )
        self.async_client = AsyncOpenAI(
            api_key=self.api_key,
            organization=self.organization
        )
    
    async def authenticate(self) -> bool:
        """Authenticate with OpenAI API.
        
        Returns:
            True if authentication successful
            
        Raises:
            AuthenticationError: If authentication fails
        """
        try:
            # Test authentication by listing models
            models = await self.async_client.models.list()
            self._authenticated = True
            logger.info(f"OpenAI authentication successful. Available models: {len(models.data)}")
            return True
            
        except openai.AuthenticationError as e:
            logger.error(f"OpenAI authentication failed: {e}")
            raise AuthenticationError(f"OpenAI authentication failed: {e}")
            
        except Exception as e:
            logger.error(f"OpenAI authentication error: {e}")
            raise AuthenticationError(f"OpenAI authentication error: {e}")
    
    async def generate(self, request: LLMRequest) -> LLMResponse:
        """Generate response using OpenAI API.
        
        Args:
            request: Standardized request object
            
        Returns:
            Standardized response object
        """
        if not self._authenticated:
            await self.authenticate()
        
        start_time = time.time()
        
        try:
            # Prepare messages
            messages = []
            if request.system_prompt:
                messages.append({"role": "system", "content": request.system_prompt})
            messages.append({"role": "user", "content": request.prompt})
            
            # Prepare request parameters
            params = {
                "model": request.model,
                "messages": messages,
                "temperature": request.temperature,
                "top_p": request.top_p,
            }
            
            if request.max_tokens:
                params["max_tokens"] = request.max_tokens
            
            if request.stop_sequences:
                params["stop"] = request.stop_sequences
            
            # Make API call
            response = await self.async_client.chat.completions.create(**params)
            
            # Parse response
            parsed = self._parse_response(response, start_time)
            
            # Extract content and usage
            content = response.choices[0].message.content or ""
            usage = {
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens
            }
            
            # Calculate cost
            cost = self.calculate_cost(usage, request.model)
            
            # Update usage stats
            self._update_usage_stats(usage, cost)
            
            # Record usage in global tracker
            tracker = get_usage_tracker()
            tracker.record_usage(
                provider=self.provider,
                model=request.model,
                prompt_tokens=usage["prompt_tokens"],
                completion_tokens=usage["completion_tokens"],
                cost=cost,
                latency_ms=parsed['latency_ms'],
                experiment_id=request.metadata.get('experiment_id') if request.metadata else None,
                run_id=request.metadata.get('run_id') if request.metadata else None
            )
            
            return LLMResponse(
                content=content,
                model=request.model,
                provider=self.provider,
                usage=usage,
                latency_ms=parsed['latency_ms'],
                timestamp=parsed['timestamp'],
                metadata=request.metadata,
                raw_response=parsed['raw_response']
            )
            
        except openai.RateLimitError as e:
            logger.warning(f"OpenAI rate limit exceeded: {e}")
            # Record rate limit error
            tracker = get_usage_tracker()
            tracker.record_error(
                provider=self.provider,
                model=request.model,
                error_type='rate_limit',
                experiment_id=request.metadata.get('experiment_id') if request.metadata else None,
                run_id=request.metadata.get('run_id') if request.metadata else None
            )
            # Extract retry-after header if available
            retry_after = getattr(e.response, 'headers', {}).get('retry-after')
            if retry_after:
                retry_after = int(retry_after)
            raise RateLimitError(str(e), retry_after)
            
        except openai.AuthenticationError as e:
            logger.error(f"OpenAI authentication error: {e}")
            # Record authentication error
            tracker = get_usage_tracker()
            tracker.record_error(
                provider=self.provider,
                model=request.model,
                error_type='auth_error',
                experiment_id=request.metadata.get('experiment_id') if request.metadata else None,
                run_id=request.metadata.get('run_id') if request.metadata else None
            )
            raise AuthenticationError(str(e))
            
        except Exception as e:
            logger.error(f"OpenAI API error: {e}")
            # Record general error
            tracker = get_usage_tracker()
            tracker.record_error(
                provider=self.provider,
                model=request.model,
                error_type='api_error',
                experiment_id=request.metadata.get('experiment_id') if request.metadata else None,
                run_id=request.metadata.get('run_id') if request.metadata else None
            )
            raise
    
    def get_available_models(self) -> List[str]:
        """Get list of available OpenAI models.
        
        Returns:
            List of model names
        """
        try:
            models = self.client.models.list()
            # Filter to chat completion models
            chat_models = [
                model.id for model in models.data 
                if any(prefix in model.id for prefix in ["gpt-3.5", "gpt-4"])
            ]
            return sorted(chat_models)
            
        except Exception as e:
            logger.error(f"Failed to fetch OpenAI models: {e}")
            # Return known models as fallback
            return list(self.MODEL_PRICING.keys())
    
    def calculate_cost(self, usage: Dict[str, int], model: str) -> float:
        """Calculate cost for OpenAI API usage.
        
        Args:
            usage: Token usage statistics
            model: Model name used
            
        Returns:
            Cost in USD
        """
        if model not in self.MODEL_PRICING:
            logger.warning(f"Unknown model for pricing: {model}")
            return 0.0
        
        input_price, output_price = self.MODEL_PRICING[model]
        
        prompt_tokens = usage.get("prompt_tokens", 0)
        completion_tokens = usage.get("completion_tokens", 0)
        
        # Calculate cost per 1K tokens
        input_cost = (prompt_tokens / 1000) * input_price
        output_cost = (completion_tokens / 1000) * output_price
        
        return input_cost + output_cost


# Register the provider
LLMProviderFactory.register_provider(LLMProvider.OPENAI, OpenAIProvider)