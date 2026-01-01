"""Base LLM interface and provider implementations."""

import time
import logging
from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional, Union
from dataclasses import dataclass
from enum import Enum
import asyncio
from datetime import datetime

logger = logging.getLogger(__name__)


class LLMProvider(Enum):
    """Supported LLM providers."""
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    GOOGLE = "google"


@dataclass
class LLMRequest:
    """Standardized LLM request format."""
    prompt: str
    model: str
    max_tokens: Optional[int] = None
    temperature: float = 0.7
    top_p: float = 1.0
    stop_sequences: Optional[List[str]] = None
    system_prompt: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None


@dataclass
class LLMResponse:
    """Standardized LLM response format."""
    content: str
    model: str
    provider: LLMProvider
    usage: Dict[str, int]  # tokens used
    latency_ms: int
    timestamp: datetime
    metadata: Optional[Dict[str, Any]] = None
    raw_response: Optional[Dict[str, Any]] = None


@dataclass
class UsageStats:
    """API usage tracking."""
    total_requests: int = 0
    total_tokens: int = 0
    total_cost: float = 0.0
    errors: int = 0
    rate_limit_hits: int = 0
    last_request: Optional[datetime] = None


class RateLimitError(Exception):
    """Raised when API rate limit is exceeded."""
    def __init__(self, message: str, retry_after: Optional[int] = None):
        super().__init__(message)
        self.retry_after = retry_after


class AuthenticationError(Exception):
    """Raised when API authentication fails."""
    pass


class LLMInterface(ABC):
    """Abstract base class for LLM provider interfaces."""
    
    def __init__(self, provider: LLMProvider, config: Dict[str, Any]):
        """Initialize LLM interface.
        
        Args:
            provider: The LLM provider type
            config: Provider-specific configuration
        """
        self.provider = provider
        self.config = config
        self.usage_stats = UsageStats()
        self._authenticated = False
        
    @abstractmethod
    async def authenticate(self) -> bool:
        """Authenticate with the LLM provider.
        
        Returns:
            True if authentication successful, False otherwise
        """
        pass
    
    @abstractmethod
    async def generate(self, request: LLMRequest) -> LLMResponse:
        """Generate response from LLM.
        
        Args:
            request: Standardized request object
            
        Returns:
            Standardized response object
            
        Raises:
            RateLimitError: When rate limit is exceeded
            AuthenticationError: When authentication fails
            Exception: For other API errors
        """
        pass
    
    @abstractmethod
    def get_available_models(self) -> List[str]:
        """Get list of available models for this provider.
        
        Returns:
            List of model names
        """
        pass
    
    @abstractmethod
    def calculate_cost(self, usage: Dict[str, int], model: str) -> float:
        """Calculate cost for API usage.
        
        Args:
            usage: Token usage statistics
            model: Model name used
            
        Returns:
            Cost in USD
        """
        pass
    
    def is_authenticated(self) -> bool:
        """Check if provider is authenticated."""
        return self._authenticated
    
    def get_usage_stats(self) -> UsageStats:
        """Get current usage statistics."""
        return self.usage_stats
    
    def reset_usage_stats(self) -> None:
        """Reset usage statistics."""
        self.usage_stats = UsageStats()
    
    async def generate_with_retry(
        self, 
        request: LLMRequest, 
        max_retries: int = 3,
        base_delay: float = 1.0
    ) -> LLMResponse:
        """Generate response with exponential backoff retry logic.
        
        Args:
            request: LLM request
            max_retries: Maximum number of retry attempts
            base_delay: Base delay for exponential backoff
            
        Returns:
            LLM response
            
        Raises:
            Exception: If all retries are exhausted
        """
        last_exception = None
        
        for attempt in range(max_retries + 1):
            try:
                return await self.generate(request)
                
            except RateLimitError as e:
                last_exception = e
                self.usage_stats.rate_limit_hits += 1
                
                if attempt == max_retries:
                    break
                    
                # Use retry_after if provided, otherwise exponential backoff
                delay = e.retry_after if e.retry_after else base_delay * (2 ** attempt)
                logger.warning(f"Rate limit hit, retrying in {delay}s (attempt {attempt + 1}/{max_retries})")
                await asyncio.sleep(delay)
                
            except AuthenticationError:
                # Don't retry authentication errors
                raise
                
            except Exception as e:
                last_exception = e
                self.usage_stats.errors += 1
                
                if attempt == max_retries:
                    break
                    
                delay = base_delay * (2 ** attempt)
                logger.warning(f"API error, retrying in {delay}s (attempt {attempt + 1}/{max_retries}): {e}")
                await asyncio.sleep(delay)
        
        # All retries exhausted
        logger.error(f"All retry attempts exhausted for {self.provider.value}")
        raise last_exception or Exception("Unknown error during retries")
    
    def _update_usage_stats(self, usage: Dict[str, int], cost: float) -> None:
        """Update usage statistics."""
        self.usage_stats.total_requests += 1
        self.usage_stats.total_tokens += usage.get('total_tokens', 0)
        self.usage_stats.total_cost += cost
        self.usage_stats.last_request = datetime.now()
    
    def _parse_response(self, raw_response: Any, start_time: float) -> Dict[str, Any]:
        """Parse provider-specific response into standard format.
        
        Args:
            raw_response: Raw response from provider
            start_time: Request start time for latency calculation
            
        Returns:
            Parsed response data
        """
        return {
            'latency_ms': int((time.time() - start_time) * 1000),
            'timestamp': datetime.now(),
            'raw_response': raw_response
        }


class LLMProviderFactory:
    """Factory for creating LLM provider instances."""
    
    _providers: Dict[LLMProvider, type] = {}
    
    @classmethod
    def register_provider(cls, provider: LLMProvider, provider_class: type) -> None:
        """Register a provider implementation.
        
        Args:
            provider: Provider enum value
            provider_class: Provider implementation class
        """
        cls._providers[provider] = provider_class
    
    @classmethod
    def create_provider(cls, provider: LLMProvider, config: Dict[str, Any]) -> LLMInterface:
        """Create provider instance.
        
        Args:
            provider: Provider type
            config: Provider configuration
            
        Returns:
            Provider instance
            
        Raises:
            ValueError: If provider not registered
        """
        if provider not in cls._providers:
            raise ValueError(f"Provider {provider.value} not registered")
        
        provider_class = cls._providers[provider]
        return provider_class(provider, config)
    
    @classmethod
    def get_available_providers(cls) -> List[LLMProvider]:
        """Get list of registered providers."""
        return list(cls._providers.keys())