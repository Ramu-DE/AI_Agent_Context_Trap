"""Google SDK provider implementation for Gemini and Vertex AI."""

import time
import logging
from typing import Dict, Any, List, Optional
from datetime import datetime

try:
    import google.generativeai as genai
    from google.cloud import aiplatform
    from google.auth import default
    from google.auth.exceptions import DefaultCredentialsError
except ImportError:
    genai = None
    aiplatform = None
    default = None
    DefaultCredentialsError = None

from .llm_interface import (
    LLMInterface, LLMProvider, LLMRequest, LLMResponse, 
    RateLimitError, AuthenticationError, LLMProviderFactory
)
from .usage_tracker import get_usage_tracker

logger = logging.getLogger(__name__)


class GoogleProvider(LLMInterface):
    """Google SDK provider implementation for Gemini and Vertex AI."""
    
    # Model pricing per 1K tokens (input, output) - approximate
    MODEL_PRICING = {
        "gemini-2.0-flash": (0.00035, 0.00105),
        "gemini-2.0-flash-001": (0.00035, 0.00105),
        "gemini-2.0-flash-lite": (0.0002, 0.0006),
        "gemini-2.0-flash-lite-001": (0.0002, 0.0006),
        "gemini-1.5-pro": (0.0035, 0.0105),
        "gemini-1.5-flash": (0.00035, 0.00105),
        "gemini-pro": (0.0005, 0.0015),
        "gemini-pro-vision": (0.0005, 0.0015),
        "text-bison": (0.001, 0.001),
        "chat-bison": (0.0005, 0.0005),
    }
    
    def __init__(self, provider: LLMProvider, config: Dict[str, Any]):
        """Initialize Google provider.
        
        Args:
            provider: Provider type (should be GOOGLE)
            config: Configuration containing api_key, project_id, etc.
        """
        super().__init__(provider, config)
        
        if genai is None or aiplatform is None:
            raise ImportError(
                "Google AI packages not installed. Run: "
                "pip install google-generativeai google-cloud-aiplatform"
            )
        
        self.api_key = config.get("api_key")
        self.project_id = config.get("project_id")
        self.location = config.get("location", "us-central1")
        
        # Initialize Gemini API
        if self.api_key:
            genai.configure(api_key=self.api_key)
        
        # Initialize Vertex AI if project_id is provided
        if self.project_id:
            try:
                aiplatform.init(project=self.project_id, location=self.location)
            except Exception as e:
                logger.warning(f"Failed to initialize Vertex AI: {e}")
        
        self._gemini_models = {}
        self._vertex_models = {}
    
    async def authenticate(self) -> bool:
        """Authenticate with Google AI services.
        
        Returns:
            True if authentication successful
            
        Raises:
            AuthenticationError: If authentication fails
        """
        auth_success = False
        
        # Test Gemini API authentication
        if self.api_key:
            try:
                # Test by listing models
                models = genai.list_models()
                model_list = list(models)
                logger.info(f"Gemini API authentication successful. Models: {len(model_list)}")
                auth_success = True
            except Exception as e:
                logger.warning(f"Gemini API authentication failed: {e}")
        
        # Test Vertex AI authentication
        if self.project_id:
            try:
                # Test by getting default credentials
                credentials, project = default()
                logger.info(f"Vertex AI authentication successful for project: {project}")
                auth_success = True
            except DefaultCredentialsError as e:
                logger.warning(f"Vertex AI authentication failed: {e}")
            except Exception as e:
                logger.warning(f"Vertex AI setup error: {e}")
        
        if not auth_success:
            raise AuthenticationError(
                "Google authentication failed. Provide either api_key for Gemini or "
                "set up Google Cloud credentials for Vertex AI"
            )
        
        self._authenticated = True
        return True
    
    async def generate(self, request: LLMRequest) -> LLMResponse:
        """Generate response using Google AI services.
        
        Args:
            request: Standardized request object
            
        Returns:
            Standardized response object
        """
        if not self._authenticated:
            await self.authenticate()
        
        start_time = time.time()
        
        try:
            # Determine if this is a Gemini or Vertex AI model
            if self._is_gemini_model(request.model):
                return await self._generate_gemini(request, start_time)
            else:
                return await self._generate_vertex(request, start_time)
                
        except Exception as e:
            # Check for rate limiting
            if "quota" in str(e).lower() or "rate" in str(e).lower():
                logger.warning(f"Google API rate limit: {e}")
                raise RateLimitError(str(e))
            
            # Check for authentication errors
            if "auth" in str(e).lower() or "permission" in str(e).lower():
                logger.error(f"Google authentication error: {e}")
                raise AuthenticationError(str(e))
            
            logger.error(f"Google API error: {e}")
            raise
    
    def _is_gemini_model(self, model: str) -> bool:
        """Check if model is a Gemini model (vs Vertex AI)."""
        gemini_prefixes = ["gemini", "models/gemini"]
        return any(model.startswith(prefix) for prefix in gemini_prefixes)
    
    async def _generate_gemini(self, request: LLMRequest, start_time: float) -> LLMResponse:
        """Generate response using Gemini API."""
        # Get or create model instance
        if request.model not in self._gemini_models:
            model_name = request.model
            if not model_name.startswith("models/"):
                model_name = f"models/{model_name}"
            
            generation_config = genai.types.GenerationConfig(
                temperature=request.temperature,
                top_p=request.top_p,
                max_output_tokens=request.max_tokens,
                stop_sequences=request.stop_sequences
            )
            
            self._gemini_models[request.model] = genai.GenerativeModel(
                model_name=model_name,
                generation_config=generation_config,
                system_instruction=request.system_prompt
            )
        
        model = self._gemini_models[request.model]
        
        # Generate response
        response = model.generate_content(request.prompt)
        
        # Parse response
        parsed = self._parse_response(response, start_time)
        
        # Extract content
        content = response.text if response.text else ""
        
        # Estimate usage (Gemini doesn't provide detailed token counts)
        usage = self._estimate_usage(request.prompt, content)
        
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
    
    async def _generate_vertex(self, request: LLMRequest, start_time: float) -> LLMResponse:
        """Generate response using Vertex AI."""
        # This is a simplified implementation - in practice you'd use
        # the specific Vertex AI model classes
        
        # For now, fall back to Gemini if Vertex AI model not available
        logger.warning(f"Vertex AI model {request.model} not implemented, falling back to Gemini")
        
        # Convert to Gemini model name
        gemini_model = "gemini-pro"
        if "chat" in request.model:
            gemini_model = "gemini-pro"
        
        # Create new request with Gemini model
        gemini_request = LLMRequest(
            prompt=request.prompt,
            model=gemini_model,
            max_tokens=request.max_tokens,
            temperature=request.temperature,
            top_p=request.top_p,
            stop_sequences=request.stop_sequences,
            system_prompt=request.system_prompt,
            metadata=request.metadata
        )
        
        return await self._generate_gemini(gemini_request, start_time)
    
    def _estimate_usage(self, prompt: str, response: str) -> Dict[str, int]:
        """Estimate token usage (rough approximation)."""
        # Rough estimation: ~4 characters per token
        prompt_tokens = len(prompt) // 4
        completion_tokens = len(response) // 4
        
        return {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens
        }
    
    def get_available_models(self) -> List[str]:
        """Get list of available Google AI models.
        
        Returns:
            List of model names
        """
        models = []
        
        # Get Gemini models
        if self.api_key:
            try:
                gemini_models = genai.list_models()
                for model in gemini_models:
                    if 'generateContent' in model.supported_generation_methods:
                        # Remove 'models/' prefix for consistency
                        model_name = model.name.replace('models/', '')
                        models.append(model_name)
            except Exception as e:
                logger.warning(f"Failed to fetch Gemini models: {e}")
        
        # Add known Vertex AI models
        vertex_models = ["text-bison", "chat-bison"]
        models.extend(vertex_models)
        
        # Add fallback models if none found
        if not models:
            models = ["gemini-2.0-flash", "gemini-2.0-flash-lite", "gemini-1.5-pro", "gemini-1.5-flash"]
        
        return sorted(list(set(models)))
    
    def calculate_cost(self, usage: Dict[str, int], model: str) -> float:
        """Calculate cost for Google AI API usage.
        
        Args:
            usage: Token usage statistics
            model: Model name used
            
        Returns:
            Cost in USD
        """
        # Normalize model name
        model_key = model.replace('models/', '')
        
        if model_key not in self.MODEL_PRICING:
            logger.warning(f"Unknown model for pricing: {model}")
            return 0.0
        
        input_price, output_price = self.MODEL_PRICING[model_key]
        
        prompt_tokens = usage.get("prompt_tokens", 0)
        completion_tokens = usage.get("completion_tokens", 0)
        
        # Calculate cost per 1K tokens
        input_cost = (prompt_tokens / 1000) * input_price
        output_cost = (completion_tokens / 1000) * output_price
        
        return input_cost + output_cost


# Register the provider
LLMProviderFactory.register_provider(LLMProvider.GOOGLE, GoogleProvider)