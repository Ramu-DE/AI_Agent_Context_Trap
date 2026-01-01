"""Anthropic provider implementation."""

import time
import logging
from typing import Dict, Any, List, Optional
from datetime import datetime

try:
    import anthropic
    from anthropic import Anthropic, AsyncAnthropic
except ImportError:
    anthropic = None
    Anthropic = None
    AsyncAnthropic = None

from .llm_interface import (
    LLMInterface, LLMProvider, LLMRequest, LLMResponse, 
    RateLimitError, AuthenticationError, LLMProviderFactory
)
from .usage_tracker import get_usage_tracker

logger = logging.getLogger(__name__)


class AnthropicProvider(LLMInterface):
    """Anthropic API provider implementation."""
    
    # Model pricing per 1K tokens (input, output)
    MODEL_PRICING = {
        "claude-3-5-sonnet-20241022": (0.003, 0.015),
        "claude-3-5-haiku-20241022": (0.001, 0.005),
        "claude-3-opus-20240229": (0.015, 0.075),
        "claude-3-sonnet-20240229": (0.003, 0.015),
        "claude-3-haiku-20240307": (0.00025, 0.00125),
        "claude-2.1": (0.008, 0.024),
        "claude-2.0": (0.008, 0.024),
        "claude-instant-1.2": (0.0008, 0.0024),
    }
    
    def __init__(self, provider: LLMProvider, config: Dict[str, Any]):
        """Initialize Anthropic provider.
        
        Args:
            provider: Provider type (should be ANTHROPIC)
            config: Configuration containing api_key
        """
        super().__init__(provider, config)
        
        if anthropic is None:
            raise ImportError("Anthropic package not installed. Run: pip install anthropic")
        
        self.api_key = config.get("api_key")
        
        if not self.api_key:
            raise ValueError("Anthropic API key is required")
        
        # Initialize clients
        self.client = Anthropic(api_key=self.api_key)
        self.async_client = AsyncAnthropic(api_key=self.api_key)
    
    async def authenticate(self) -> bool:
        """Authenticate with Anthropic API.
        
        Returns:
            True if authentication successful
            
        Raises:
            AuthenticationError: If authentication fails
        """
        try:
            # Test authentication by making a simple request
            test_message = await self.async_client.messages.create(
                model="claude-3-haiku-20240307",
                max_tokens=10,
                messages=[{"role": "user", "content": "Hi"}]
            )
            
            self._authenticated = True
            logger.info("Anthropic authentication successful")
            return True
            
        except anthropic.AuthenticationError as e:
            logger.error(f"Anthropic authentication failed: {e}")
            raise AuthenticationError(f"Anthropic authentication failed: {e}")
            
        except anthropic.PermissionDeniedError as e:
            logger.error(f"Anthropic permission denied: {e}")
            raise AuthenticationError(f"Anthropic permission denied: {e}")
            
        except Exception as e:
            logger.error(f"Anthropic authentication error: {e}")
            raise AuthenticationError(f"Anthropic authentication error: {e}")
    
    async def generate(self, request: LLMRequest) -> LLMResponse:
        """Generate response using Anthropic API.
        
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
            messages = [{"role": "user", "content": request.prompt}]
            
            # Prepare request parameters
            params = {
                "model": request.model,
                "messages": messages,
                "max_tokens": request.max_tokens or 4096,
                "temperature": request.temperature,
                "top_p": request.top_p,
            }
            
            # Add system prompt if provided
            if request.system_prompt:
                params["system"] = request.system_prompt
            
            # Add stop sequences if provided
            if request.stop_sequences:
                params["stop_sequences"] = request.stop_sequences
            
            # Make API call
            response = await self.async_client.messages.create(**params)
            
            # Parse response
            parsed = self._parse_response(response, start_time)
            
            # Extract content
            content = ""
            if response.content:
                # Anthropic returns a list of content blocks
                content_blocks = []
                for block in response.content:
                    if hasattr(block, 'text'):
                        content_blocks.append(block.text)
                content = "".join(content_blocks)
            
            # Extract usage
            usage = {
                "prompt_tokens": response.usage.input_tokens,
                "completion_tokens": response.usage.output_tokens,
                "total_tokens": response.usage.input_tokens + response.usage.output_tokens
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
                latency_ms=parsed['latency_ms']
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
            
        except anthropic.RateLimitError as e:
            logger.warning(f"Anthropic rate limit exceeded: {e}")
            # Extract retry-after from headers if available
            retry_after = None
            if hasattr(e, 'response') and e.response:
                retry_after = e.response.headers.get('retry-after')
                if retry_after:
                    retry_after = int(retry_after)
            raise RateLimitError(str(e), retry_after)
            
        except anthropic.AuthenticationError as e:
            logger.error(f"Anthropic authentication error: {e}")
            raise AuthenticationError(str(e))
            
        except anthropic.PermissionDeniedError as e:
            logger.error(f"Anthropic permission denied: {e}")
            raise AuthenticationError(str(e))
            
        except Exception as e:
            logger.error(f"Anthropic API error: {e}")
            raise
    
    def get_available_models(self) -> List[str]:
        """Get list of available Anthropic models.
        
        Returns:
            List of model names
        """
        # Anthropic doesn't provide a models endpoint, so return known models
        return list(self.MODEL_PRICING.keys())
    
    def calculate_cost(self, usage: Dict[str, int], model: str) -> float:
        """Calculate cost for Anthropic API usage.
        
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
LLMProviderFactory.register_provider(LLMProvider.ANTHROPIC, AnthropicProvider)