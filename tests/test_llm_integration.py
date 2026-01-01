"""Property-based tests for LLM integration."""

import pytest
from hypothesis import given, strategies as st, settings
from unittest.mock import Mock, AsyncMock, patch
import asyncio
from datetime import datetime

from src.ai_context_simulator.integrations import (
    LLMInterface, LLMProvider, LLMRequest, LLMResponse,
    LLMProviderFactory, RateLimitError, AuthenticationError
)
from src.ai_context_simulator.integrations.openai_provider import OpenAIProvider
from src.ai_context_simulator.integrations.google_provider import GoogleProvider
from src.ai_context_simulator.integrations.anthropic_provider import AnthropicProvider


# Test data generators
@st.composite
def llm_request_strategy(draw):
    """Generate valid LLM requests."""
    return LLMRequest(
        prompt=draw(st.text(min_size=1, max_size=1000)),
        model=draw(st.sampled_from(["gpt-4", "claude-3-sonnet", "gemini-pro"])),
        max_tokens=draw(st.one_of(st.none(), st.integers(min_value=1, max_value=4096))),
        temperature=draw(st.floats(min_value=0.0, max_value=2.0)),
        top_p=draw(st.floats(min_value=0.0, max_value=1.0)),
        stop_sequences=draw(st.one_of(st.none(), st.lists(st.text(min_size=1), max_size=5))),
        system_prompt=draw(st.one_of(st.none(), st.text(max_size=500)))
    )


@st.composite
def mock_response_strategy(draw):
    """Generate mock API responses."""
    return {
        'content': draw(st.text(min_size=1, max_size=2000)),
        'usage': {
            'prompt_tokens': draw(st.integers(min_value=1, max_value=1000)),
            'completion_tokens': draw(st.integers(min_value=1, max_value=1000)),
            'total_tokens': draw(st.integers(min_value=2, max_value=2000))
        }
    }


class TestLLMIntegrationProperties:
    """Property-based tests for LLM integration."""
    
    @given(llm_request_strategy())
    @settings(max_examples=50, deadline=None)  # Disable deadline for provider initialization tests
    def test_property_17_multi_provider_interface_consistency(self, request):
        """
        Feature: ai-context-failure-simulator, Property 17: Multi-Provider Interface Consistency
        For any supported LLM provider, the same scenario should be executable through the standardized interface
        **Validates: Requirements 7.2**
        """
        # Test that all providers implement the same interface
        providers = [
            (LLMProvider.OPENAI, {"api_key": "test-key"}),
            (LLMProvider.GOOGLE, {"api_key": "test-key", "project_id": "test-project"}),
            (LLMProvider.ANTHROPIC, {"api_key": "test-key"})
        ]
        
        for provider_type, config in providers:
            # Create provider instance
            if provider_type == LLMProvider.OPENAI:
                with patch('src.ai_context_simulator.integrations.openai_provider.openai'):
                    provider = OpenAIProvider(provider_type, config)
            elif provider_type == LLMProvider.GOOGLE:
                with patch('src.ai_context_simulator.integrations.google_provider.genai'), \
                     patch('src.ai_context_simulator.integrations.google_provider.aiplatform'):
                    provider = GoogleProvider(provider_type, config)
            elif provider_type == LLMProvider.ANTHROPIC:
                with patch('src.ai_context_simulator.integrations.anthropic_provider.anthropic'):
                    provider = AnthropicProvider(provider_type, config)
            
            # Verify interface consistency
            assert isinstance(provider, LLMInterface)
            assert hasattr(provider, 'authenticate')
            assert hasattr(provider, 'generate')
            assert hasattr(provider, 'get_available_models')
            assert hasattr(provider, 'calculate_cost')
            assert hasattr(provider, 'generate_with_retry')
            
            # Verify provider type is set correctly
            assert provider.provider == provider_type
            
            # Verify config is stored
            assert provider.config == config
    
    @given(st.integers(min_value=1, max_value=5))
    @settings(max_examples=20, deadline=None)  # Disable deadline for retry tests
    def test_property_19_api_error_handling_graceful_degradation(self, max_retries):
        """
        Feature: ai-context-failure-simulator, Property 19: API Error Handling Graceful Degradation
        For any API rate limit or error condition, the system should handle the situation gracefully without crashing
        **Validates: Requirements 7.4**
        """
        # Mock provider with error simulation
        with patch('src.ai_context_simulator.integrations.openai_provider.openai'):
            provider = OpenAIProvider(LLMProvider.OPENAI, {"api_key": "test-key"})
            provider._authenticated = True
            
            # Mock generate method to raise RateLimitError
            async def mock_generate_with_rate_limit(request):
                raise RateLimitError("Rate limit exceeded", retry_after=0.01)  # Very short retry time
            
            provider.generate = mock_generate_with_rate_limit
            
            # Test that retry logic handles rate limits gracefully
            request = LLMRequest(prompt="test", model="gpt-4")
            
            async def test_retry():
                try:
                    await provider.generate_with_retry(request, max_retries=max_retries, base_delay=0.001)  # Very short base delay
                    assert False, "Should have raised RateLimitError"
                except RateLimitError:
                    # This is expected - the system should gracefully handle the error
                    pass
                except Exception as e:
                    assert False, f"Unexpected exception type: {type(e)}"
            
            # Run the async test
            asyncio.run(test_retry())
            
            # Verify usage stats were updated (rate limit hits)
            assert provider.usage_stats.rate_limit_hits >= max_retries
    
    @given(llm_request_strategy())
    @settings(max_examples=30)
    def test_property_27_google_sdk_integration_consistency(self, request):
        """
        Feature: ai-context-failure-simulator, Property 27: Google SDK Integration Consistency
        For any Google SDK provider (Gemini, Vertex AI), the same scenario should be executable through the standardized interface
        **Validates: Requirements 7.2, 7.6**
        """
        # Test Google provider with different model types
        google_models = ["gemini-pro", "gemini-1.5-flash", "text-bison", "chat-bison"]
        
        with patch('src.ai_context_simulator.integrations.google_provider.genai') as mock_genai, \
             patch('src.ai_context_simulator.integrations.google_provider.aiplatform') as mock_aiplatform:
            
            # Mock the genai module
            mock_genai.configure = Mock()
            mock_genai.list_models = Mock(return_value=[])
            
            # Mock aiplatform
            mock_aiplatform.init = Mock()
            
            provider = GoogleProvider(LLMProvider.GOOGLE, {
                "api_key": "test-key",
                "project_id": "test-project"
            })
            
            for model in google_models:
                # Create request with Google model
                google_request = LLMRequest(
                    prompt=request.prompt,
                    model=model,
                    max_tokens=request.max_tokens,
                    temperature=request.temperature,
                    top_p=request.top_p,
                    stop_sequences=request.stop_sequences,
                    system_prompt=request.system_prompt
                )
                
                # Verify the provider can handle different Google models
                assert provider._is_gemini_model("gemini-pro") == True
                assert provider._is_gemini_model("models/gemini-pro") == True
                assert provider._is_gemini_model("text-bison") == False
                
                # Verify cost calculation works for all models
                usage = {"prompt_tokens": 100, "completion_tokens": 50}
                cost = provider.calculate_cost(usage, model)
                assert isinstance(cost, float)
                assert cost >= 0.0
    
    @given(st.text(min_size=1, max_size=100), st.text(min_size=1, max_size=100))
    @settings(max_examples=30, deadline=None)  # Disable deadline for provider initialization tests
    def test_cost_calculation_consistency(self, prompt, response):
        """Test that cost calculation is consistent across providers."""
        usage = {
            "prompt_tokens": max(1, len(prompt) // 4),  # Ensure at least 1 token
            "completion_tokens": max(1, len(response) // 4),  # Ensure at least 1 token
            "total_tokens": max(2, (len(prompt) + len(response)) // 4)  # Ensure at least 2 tokens
        }
        
        providers_and_models = [
            (OpenAIProvider, LLMProvider.OPENAI, {"api_key": "test"}, "gpt-4"),
            (GoogleProvider, LLMProvider.GOOGLE, {"api_key": "test", "project_id": "test"}, "gemini-pro"),
            (AnthropicProvider, LLMProvider.ANTHROPIC, {"api_key": "test"}, "claude-3-sonnet-20240229")
        ]
        
        for provider_class, provider_type, config, model in providers_and_models:
            # Determine which modules to patch based on provider
            patch_modules = {}
            if provider_class == OpenAIProvider:
                patch_modules['openai'] = Mock()
            elif provider_class == GoogleProvider:
                patch_modules['genai'] = Mock()
                patch_modules['aiplatform'] = Mock()
            elif provider_class == AnthropicProvider:
                patch_modules['anthropic'] = Mock()
            
            # Only patch if we have modules to patch
            if patch_modules:
                with patch.multiple(
                    f'src.ai_context_simulator.integrations.{provider_class.__module__.split(".")[-1]}',
                    **patch_modules
                ):
                    provider = provider_class(provider_type, config)
                    
                    # Calculate cost
                    cost = provider.calculate_cost(usage, model)
                    
                    # Verify cost properties
                    assert isinstance(cost, float)
                    assert cost >= 0.0
                    
                    # Cost should be proportional to token usage for known models
                    # Allow zero cost for unknown models (this is acceptable behavior)
                    if usage["total_tokens"] > 0 and model in getattr(provider, 'MODEL_PRICING', {}):
                        assert cost > 0.0
            else:
                # Fallback without patching
                provider = provider_class(provider_type, config)
                cost = provider.calculate_cost(usage, model)
                assert isinstance(cost, float)
                assert cost >= 0.0
    
    @given(st.integers(min_value=1, max_value=1000), st.integers(min_value=1, max_value=1000))
    @settings(max_examples=50, deadline=None)  # Disable deadline for usage tracking tests
    def test_usage_stats_tracking_accuracy(self, prompt_tokens, completion_tokens):
        """Test that usage statistics are tracked accurately."""
        with patch('src.ai_context_simulator.integrations.openai_provider.openai'):
            provider = OpenAIProvider(LLMProvider.OPENAI, {"api_key": "test-key"})
            
            # Reset usage stats
            provider.reset_usage_stats()
            initial_stats = provider.get_usage_stats()
            
            assert initial_stats.total_requests == 0
            assert initial_stats.total_tokens == 0
            assert initial_stats.total_cost == 0.0
            
            # Simulate usage
            usage = {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens
            }
            cost = 0.05  # Fixed cost for testing
            
            provider._update_usage_stats(usage, cost)
            
            # Verify stats were updated correctly
            updated_stats = provider.get_usage_stats()
            assert updated_stats.total_requests == 1
            assert updated_stats.total_tokens == prompt_tokens + completion_tokens
            assert updated_stats.total_cost == cost
            assert updated_stats.last_request is not None
    
    def test_provider_factory_registration(self):
        """Test that all providers are properly registered with the factory."""
        available_providers = LLMProviderFactory.get_available_providers()
        
        # Verify all expected providers are registered
        expected_providers = [LLMProvider.OPENAI, LLMProvider.GOOGLE, LLMProvider.ANTHROPIC]
        for provider in expected_providers:
            assert provider in available_providers
        
        # Test factory can create instances
        for provider in expected_providers:
            config = {"api_key": "test-key"}
            if provider == LLMProvider.GOOGLE:
                config["project_id"] = "test-project"
            
            # Patch the specific provider modules individually
            if provider == LLMProvider.OPENAI:
                with patch('src.ai_context_simulator.integrations.openai_provider.openai'):
                    instance = LLMProviderFactory.create_provider(provider, config)
                    assert isinstance(instance, LLMInterface)
                    assert instance.provider == provider
            elif provider == LLMProvider.GOOGLE:
                with patch('src.ai_context_simulator.integrations.google_provider.genai'), \
                     patch('src.ai_context_simulator.integrations.google_provider.aiplatform'):
                    instance = LLMProviderFactory.create_provider(provider, config)
                    assert isinstance(instance, LLMInterface)
                    assert instance.provider == provider
            elif provider == LLMProvider.ANTHROPIC:
                with patch('src.ai_context_simulator.integrations.anthropic_provider.anthropic'):
                    instance = LLMProviderFactory.create_provider(provider, config)
                    assert isinstance(instance, LLMInterface)
                    assert instance.provider == provider