"""Property-based tests for usage tracking functionality."""

import pytest
from datetime import datetime, timedelta
from unittest.mock import patch, MagicMock
from hypothesis import given, strategies as st, settings, assume
from pathlib import Path
import tempfile
import json

from src.ai_context_simulator.integrations.usage_tracker import (
    UsageTracker, UsageRecord, get_usage_tracker, LLMProvider
)


class TestUsageTrackingProperties:
    """Property-based tests for usage tracking accuracy."""
    
    def setup_method(self):
        """Set up test environment."""
        # Create temporary storage for each test
        self.temp_dir = tempfile.mkdtemp()
        self.storage_path = Path(self.temp_dir) / "test_usage.json"
        # Ensure clean state by removing any existing file
        if self.storage_path.exists():
            self.storage_path.unlink()
        # Create a fresh tracker instance with isolated storage
        self.tracker = UsageTracker(str(self.storage_path))
        # Clear any existing records to ensure clean state
        self.tracker._records = []
    
    def teardown_method(self):
        """Clean up test environment."""
        if self.storage_path.exists():
            self.storage_path.unlink()
        # Clean up temp directory
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    @given(
        provider=st.sampled_from([LLMProvider.OPENAI, LLMProvider.ANTHROPIC, LLMProvider.GOOGLE]),
        model=st.text(min_size=1, max_size=50),
        prompt_tokens=st.integers(min_value=1, max_value=10000),
        completion_tokens=st.integers(min_value=1, max_value=10000),
        cost=st.floats(min_value=0.0001, max_value=100.0),
        latency_ms=st.integers(min_value=1, max_value=60000)
    )
    @settings(max_examples=100, deadline=None)
    def test_usage_tracking_accuracy(self, provider, model, prompt_tokens, completion_tokens, cost, latency_ms):
        """
        **Feature: ai-context-failure-simulator, Property 20: Usage Tracking Accuracy**
        
        For any valid usage record, the tracked data should accurately reflect 
        the actual API usage including tokens, costs, and performance metrics.
        **Validates: Requirements 7.5**
        """
        # Create a fresh tracker for this test run
        temp_path = Path(self.temp_dir) / f"test_{hash((provider, model, prompt_tokens, completion_tokens))}.json"
        tracker = UsageTracker(str(temp_path))
        
        # Record usage
        tracker.record_usage(
            provider=provider,
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cost=cost,
            latency_ms=latency_ms
        )
        
        # Get usage summary
        summary = tracker.get_usage_summary()
        
        # Verify accuracy
        assert summary.total_requests == 1
        assert summary.total_tokens == prompt_tokens + completion_tokens
        assert abs(summary.total_cost - cost) < 0.0001  # Float precision tolerance
        assert summary.average_latency_ms == latency_ms
        
        # Verify provider breakdown
        assert provider.value in summary.provider_breakdown
        provider_stats = summary.provider_breakdown[provider.value]
        assert provider_stats['requests'] == 1
        assert provider_stats['tokens'] == prompt_tokens + completion_tokens
        assert abs(provider_stats['cost'] - cost) < 0.0001
        assert provider_stats['average_latency_ms'] == latency_ms
        
        # Verify model breakdown
        assert model in summary.model_breakdown
        model_stats = summary.model_breakdown[model]
        assert model_stats['requests'] == 1
        assert model_stats['tokens'] == prompt_tokens + completion_tokens
        assert abs(model_stats['cost'] - cost) < 0.0001
        assert model_stats['average_latency_ms'] == latency_ms
    
    @given(
        records=st.lists(
            st.tuples(
                st.sampled_from([LLMProvider.OPENAI, LLMProvider.ANTHROPIC, LLMProvider.GOOGLE]),
                st.text(min_size=1, max_size=20),
                st.integers(min_value=1, max_value=1000),
                st.integers(min_value=1, max_value=1000),
                st.floats(min_value=0.001, max_value=10.0),
                st.integers(min_value=10, max_value=5000)
            ),
            min_size=1,
            max_size=50
        )
    )
    @settings(max_examples=50, deadline=None)
    def test_aggregated_usage_accuracy(self, records):
        """
        **Feature: ai-context-failure-simulator, Property 20: Usage Tracking Accuracy**
        
        For any collection of usage records, aggregated statistics should 
        accurately sum individual record values.
        **Validates: Requirements 7.5**
        """
        # Create a fresh tracker for this test run
        temp_path = Path(self.temp_dir) / f"test_agg_{hash(tuple(records))}.json"
        tracker = UsageTracker(str(temp_path))
        
        # Record all usage
        expected_total_requests = len(records)
        expected_total_tokens = 0
        expected_total_cost = 0.0
        expected_total_latency = 0
        
        for provider, model, prompt_tokens, completion_tokens, cost, latency_ms in records:
            tracker.record_usage(
                provider=provider,
                model=model,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                cost=cost,
                latency_ms=latency_ms
            )
            expected_total_tokens += prompt_tokens + completion_tokens
            expected_total_cost += cost
            expected_total_latency += latency_ms
        
        expected_avg_latency = expected_total_latency / expected_total_requests
        
        # Get summary and verify
        summary = tracker.get_usage_summary()
        
        assert summary.total_requests == expected_total_requests
        assert summary.total_tokens == expected_total_tokens
        assert abs(summary.total_cost - expected_total_cost) < 0.001
        assert abs(summary.average_latency_ms - expected_avg_latency) < 0.1
    
    @given(
        provider=st.sampled_from([LLMProvider.OPENAI, LLMProvider.ANTHROPIC, LLMProvider.GOOGLE]),
        model=st.text(min_size=1, max_size=20),
        error_types=st.lists(
            st.sampled_from(['rate_limit', 'auth_error', 'timeout', 'api_error']),
            min_size=1,
            max_size=10
        )
    )
    @settings(max_examples=30, deadline=None)
    def test_error_tracking_accuracy(self, provider, model, error_types):
        """
        **Feature: ai-context-failure-simulator, Property 20: Usage Tracking Accuracy**
        
        For any collection of error records, error statistics should 
        accurately reflect the types and frequencies of errors.
        **Validates: Requirements 7.5**
        """
        # Record errors
        rate_limit_count = 0
        for error_type in error_types:
            self.tracker.record_error(
                provider=provider,
                model=model,
                error_type=error_type
            )
            if error_type == 'rate_limit':
                rate_limit_count += 1
        
        # Get summary and verify
        summary = self.tracker.get_usage_summary()
        
        assert summary.error_count == len(error_types)
        assert summary.rate_limit_count == rate_limit_count
        
        # Verify provider breakdown includes error tracking
        provider_stats = summary.provider_breakdown[provider.value]
        assert provider_stats['errors'] == len(error_types)
        assert provider_stats['error_rate'] == 1.0  # All requests were errors
    
    @given(
        successful_records=st.lists(
            st.tuples(
                st.sampled_from([LLMProvider.OPENAI, LLMProvider.ANTHROPIC]),
                st.text(min_size=1, max_size=20),
                st.integers(min_value=1, max_value=1000),
                st.integers(min_value=1, max_value=1000),
                st.floats(min_value=0.001, max_value=5.0),
                st.integers(min_value=100, max_value=2000)
            ),
            min_size=1,
            max_size=20
        ),
        error_records=st.lists(
            st.tuples(
                st.sampled_from([LLMProvider.OPENAI, LLMProvider.ANTHROPIC]),
                st.text(min_size=1, max_size=20),
                st.sampled_from(['rate_limit', 'auth_error', 'timeout'])
            ),
            min_size=0,
            max_size=10
        )
    )
    @settings(max_examples=30, deadline=None)
    def test_mixed_success_error_tracking(self, successful_records, error_records):
        """
        **Feature: ai-context-failure-simulator, Property 20: Usage Tracking Accuracy**
        
        For any mix of successful and error records, statistics should 
        accurately separate and track both types.
        **Validates: Requirements 7.5**
        """
        # Record successful usage
        for provider, model, prompt_tokens, completion_tokens, cost, latency_ms in successful_records:
            self.tracker.record_usage(
                provider=provider,
                model=model,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                cost=cost,
                latency_ms=latency_ms
            )
        
        # Record errors
        for provider, model, error_type in error_records:
            self.tracker.record_error(
                provider=provider,
                model=model,
                error_type=error_type
            )
        
        # Get summary and verify
        summary = self.tracker.get_usage_summary()
        
        total_requests = len(successful_records) + len(error_records)
        success_rate = len(successful_records) / total_requests if total_requests > 0 else 0
        
        assert summary.total_requests == total_requests
        assert summary.error_count == len(error_records)
        assert abs(summary.performance_metrics['success_rate'] - success_rate) < 0.001
        
        # Only successful records should contribute to cost and token counts
        expected_tokens = sum(prompt + completion for _, _, prompt, completion, _, _ in successful_records)
        expected_cost = sum(cost for _, _, _, _, cost, _ in successful_records)
        
        assert summary.total_tokens == expected_tokens
        assert abs(summary.total_cost - expected_cost) < 0.001
    
    @given(
        records=st.lists(
            st.tuples(
                st.sampled_from([LLMProvider.OPENAI, LLMProvider.ANTHROPIC, LLMProvider.GOOGLE]),
                st.text(min_size=1, max_size=20),
                st.integers(min_value=1, max_value=1000),
                st.integers(min_value=1, max_value=1000),
                st.floats(min_value=0.001, max_value=5.0),
                st.integers(min_value=50, max_value=3000)
            ),
            min_size=2,
            max_size=20
        )
    )
    @settings(max_examples=30, deadline=None)
    def test_cost_efficiency_calculation_accuracy(self, records):
        """
        **Feature: ai-context-failure-simulator, Property 20: Usage Tracking Accuracy**
        
        For any collection of usage records, cost efficiency metrics should 
        accurately calculate cost per token ratios.
        **Validates: Requirements 7.5**
        """
        # Record usage
        provider_totals = {}
        for provider, model, prompt_tokens, completion_tokens, cost, latency_ms in records:
            self.tracker.record_usage(
                provider=provider,
                model=model,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                cost=cost,
                latency_ms=latency_ms
            )
            
            # Track expected totals by provider
            if provider.value not in provider_totals:
                provider_totals[provider.value] = {'cost': 0, 'tokens': 0}
            provider_totals[provider.value]['cost'] += cost
            provider_totals[provider.value]['tokens'] += prompt_tokens + completion_tokens
        
        # Get summary and verify cost efficiency
        summary = self.tracker.get_usage_summary()
        
        for provider_name, totals in provider_totals.items():
            expected_efficiency = totals['cost'] / totals['tokens']
            actual_efficiency = summary.cost_efficiency[provider_name]
            assert abs(actual_efficiency - expected_efficiency) < 0.000001
    
    @given(
        records=st.lists(
            st.tuples(
                st.sampled_from([LLMProvider.OPENAI, LLMProvider.ANTHROPIC]),
                st.text(min_size=1, max_size=20),
                st.integers(min_value=1, max_value=500),
                st.integers(min_value=1, max_value=500),
                st.floats(min_value=0.001, max_value=2.0),
                st.integers(min_value=100, max_value=5000)
            ),
            min_size=5,
            max_size=30
        )
    )
    @settings(max_examples=20, deadline=None)
    def test_performance_metrics_accuracy(self, records):
        """
        **Feature: ai-context-failure-simulator, Property 20: Usage Tracking Accuracy**
        
        For any collection of usage records, performance metrics should 
        accurately calculate latency percentiles and throughput.
        **Validates: Requirements 7.5**
        """
        # Record usage
        all_latencies = []
        for provider, model, prompt_tokens, completion_tokens, cost, latency_ms in records:
            self.tracker.record_usage(
                provider=provider,
                model=model,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                cost=cost,
                latency_ms=latency_ms
            )
            all_latencies.append(latency_ms)
        
        # Get summary and verify performance metrics
        summary = self.tracker.get_usage_summary()
        
        # Verify success rate (all records are successful)
        assert summary.performance_metrics['success_rate'] == 1.0
        
        # Verify latency calculations
        all_latencies.sort()
        expected_median = all_latencies[len(all_latencies) // 2]
        
        # The median should be close to our calculated median
        # (exact match depends on the percentile calculation method)
        assert abs(summary.performance_metrics['p50_latency_ms'] - expected_median) <= max(all_latencies) * 0.1
    
    @given(
        records=st.lists(
            st.tuples(
                st.sampled_from([LLMProvider.OPENAI, LLMProvider.ANTHROPIC]),
                st.text(min_size=1, max_size=20),
                st.integers(min_value=1, max_value=100),
                st.integers(min_value=1, max_value=100),
                st.floats(min_value=0.001, max_value=1.0),
                st.integers(min_value=100, max_value=1000)
            ),
            min_size=1,
            max_size=10
        )
    )
    @settings(max_examples=20, deadline=None)
    def test_persistence_accuracy(self, records):
        """
        **Feature: ai-context-failure-simulator, Property 20: Usage Tracking Accuracy**
        
        For any collection of usage records, data should persist accurately 
        across tracker instances (save/load round trip).
        **Validates: Requirements 7.5**
        """
        # Record usage in first tracker instance
        for provider, model, prompt_tokens, completion_tokens, cost, latency_ms in records:
            self.tracker.record_usage(
                provider=provider,
                model=model,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                cost=cost,
                latency_ms=latency_ms
            )
        
        # Get summary from first instance
        original_summary = self.tracker.get_usage_summary()
        
        # Force save
        self.tracker._save_data()
        
        # Create new tracker instance with same storage path
        new_tracker = UsageTracker(str(self.storage_path))
        new_summary = new_tracker.get_usage_summary()
        
        # Verify data persisted accurately
        assert new_summary.total_requests == original_summary.total_requests
        assert new_summary.total_tokens == original_summary.total_tokens
        assert abs(new_summary.total_cost - original_summary.total_cost) < 0.001
        assert abs(new_summary.average_latency_ms - original_summary.average_latency_ms) < 0.1
        
        # Verify provider breakdown persisted
        for provider_name, original_stats in original_summary.provider_breakdown.items():
            new_stats = new_summary.provider_breakdown[provider_name]
            assert new_stats['requests'] == original_stats['requests']
            assert new_stats['tokens'] == original_stats['tokens']
            assert abs(new_stats['cost'] - original_stats['cost']) < 0.001