"""Property-based tests for core data models."""

import json
from datetime import datetime
from typing import Dict, Any

import pytest
from hypothesis import given, strategies as st, settings, HealthCheck
from hypothesis.strategies import composite
from pydantic import ValidationError

from src.ai_context_simulator.core.models import (
    ScenarioConfig,
    SimulationResult,
    PerformanceMetrics,
    ModelConfig,
    ContextStats,
    AgentResponse,
    FailureAnalysis,
    NoiseConfig,
    SuccessCriteria,
    ScenarioType,
    NoiseType,
    RealismLevel,
    ComparisonResult
)


# Strategy generators for complex types
@composite
def noise_config_strategy(draw):
    """Generate valid NoiseConfig instances."""
    return NoiseConfig(
        ratio=draw(st.floats(min_value=0.0, max_value=1.0)),
        types=draw(st.lists(st.sampled_from(NoiseType), min_size=1, max_size=3)),
        realism=draw(st.sampled_from(RealismLevel))
    )


@composite
def success_criteria_strategy(draw):
    """Generate valid SuccessCriteria instances."""
    return SuccessCriteria(
        target_accuracy=draw(st.floats(min_value=0.0, max_value=1.0)),
        required_instruction_following=draw(st.booleans()),
        max_response_time_ms=draw(st.one_of(st.none(), st.integers(min_value=1, max_value=60000))),
        custom_metrics=draw(st.dictionaries(st.text(min_size=1), st.one_of(st.integers(), st.floats(), st.text())))
    )


@composite
def scenario_config_strategy(draw):
    """Generate valid ScenarioConfig instances."""
    return ScenarioConfig(
        id=draw(st.text(min_size=1, max_size=20, alphabet=st.characters(whitelist_categories=('Lu', 'Ll', 'Nd'), whitelist_characters='-_'))),
        name=draw(st.text(min_size=1, max_size=50)),
        description=draw(st.text(min_size=1, max_size=200)),
        type=draw(st.sampled_from(ScenarioType)),
        base_context=draw(st.text(min_size=1, max_size=500)),
        critical_instructions=draw(st.lists(st.text(min_size=1, max_size=100), min_size=1, max_size=3)),
        noise_config=draw(noise_config_strategy()),
        success_criteria=draw(success_criteria_strategy()),
        domain=draw(st.text(min_size=1, max_size=20))
    )


@composite
def model_config_strategy(draw):
    """Generate valid ModelConfig instances."""
    return ModelConfig(
        provider=draw(st.sampled_from(["openai", "anthropic", "google"])),
        model_name=draw(st.text(min_size=1, max_size=50)),
        temperature=draw(st.floats(min_value=0.0, max_value=2.0)),
        max_tokens=draw(st.one_of(st.none(), st.integers(min_value=1, max_value=8192))),
        top_p=draw(st.one_of(st.none(), st.floats(min_value=0.0, max_value=1.0))),
        frequency_penalty=draw(st.one_of(st.none(), st.floats(min_value=-2.0, max_value=2.0))),
        presence_penalty=draw(st.one_of(st.none(), st.floats(min_value=-2.0, max_value=2.0))),
        custom_params=draw(st.dictionaries(st.text(min_size=1), st.one_of(st.integers(), st.floats(), st.text())))
    )


@composite
def context_stats_strategy(draw):
    """Generate valid ContextStats instances."""
    total_tokens = draw(st.integers(min_value=1, max_value=10000))
    signal_tokens = draw(st.integers(min_value=0, max_value=total_tokens))
    noise_tokens = total_tokens - signal_tokens
    
    return ContextStats(
        total_tokens=total_tokens,
        signal_tokens=signal_tokens,
        noise_tokens=noise_tokens,
        signal_ratio=signal_tokens / total_tokens if total_tokens > 0 else 0.0,
        conflict_count=draw(st.integers(min_value=0, max_value=10)),
        instruction_positions=draw(st.lists(st.integers(min_value=0, max_value=total_tokens), max_size=5))
    )


@composite
def agent_response_strategy(draw):
    """Generate valid AgentResponse instances."""
    return AgentResponse(
        content=draw(st.text(min_size=1, max_size=1000)),
        model_config_used=draw(model_config_strategy()),
        latency_ms=draw(st.integers(min_value=1, max_value=60000)),
        token_count=draw(st.one_of(st.none(), st.integers(min_value=1, max_value=1000))),
        finish_reason=draw(st.one_of(st.none(), st.sampled_from(["stop", "length", "content_filter"])))
    )


@composite
def failure_analysis_strategy(draw):
    """Generate valid FailureAnalysis instances."""
    return FailureAnalysis(
        instruction_followed=draw(st.dictionaries(st.text(min_size=1), st.booleans(), max_size=5)),
        conflicts_resolved=draw(st.dictionaries(st.text(min_size=1), st.text(min_size=1), max_size=5)),
        pattern_matching_appropriate=draw(st.booleans()),
        failure_categories=draw(st.lists(st.text(min_size=1), max_size=5)),
        confidence_score=draw(st.floats(min_value=0.0, max_value=1.0))
    )


@composite
def performance_metrics_strategy(draw):
    """Generate valid PerformanceMetrics instances."""
    total_runs = draw(st.integers(min_value=1, max_value=1000))
    successful_runs = draw(st.integers(min_value=0, max_value=total_runs))
    failed_runs = total_runs - successful_runs
    
    return PerformanceMetrics(
        task_success_rate=draw(st.floats(min_value=0.0, max_value=1.0)),
        instruction_following_rate=draw(st.floats(min_value=0.0, max_value=1.0)),
        conflict_resolution_accuracy=draw(st.floats(min_value=0.0, max_value=1.0)),
        pattern_matching_appropriate=draw(st.booleans()),
        response_quality=draw(st.floats(min_value=1.0, max_value=10.0)),
        context_utilization=draw(st.floats(min_value=0.0, max_value=1.0)),
        cost_per_task=draw(st.floats(min_value=0.0, max_value=100.0)),
        latency_ms=draw(st.integers(min_value=1, max_value=60000)),
        total_runs=total_runs,
        successful_runs=successful_runs,
        failed_runs=failed_runs
    )


@composite
def simulation_result_strategy(draw):
    """Generate valid SimulationResult instances."""
    return SimulationResult(
        scenario_id=draw(st.text(min_size=1, max_size=50)),
        model_config_used=draw(model_config_strategy()),
        context_stats=draw(context_stats_strategy()),
        performance=draw(performance_metrics_strategy()),
        agent_responses=draw(st.lists(agent_response_strategy(), min_size=1, max_size=3)),
        failure_analysis=draw(failure_analysis_strategy()),
        mlflow_experiment_id=draw(st.one_of(st.none(), st.text(min_size=1))),
        mlflow_run_id=draw(st.one_of(st.none(), st.text(min_size=1))),
        execution_time_ms=draw(st.integers(min_value=1, max_value=300000)),
        context_content=draw(st.one_of(st.none(), st.text(max_size=1000)))
    )


class TestDataModelRoundTrip:
    """Property-based tests for data model serialization round trips."""
    
    @given(scenario_config_strategy())
    @settings(suppress_health_check=[HealthCheck.too_slow], max_examples=50)
    def test_scenario_config_round_trip(self, scenario_config: ScenarioConfig):
        """
        **Feature: ai-context-failure-simulator, Property 1: Scenario Storage Round Trip**
        **Validates: Requirements 1.1, 1.3**
        
        For any valid scenario configuration, creating and then retrieving the scenario 
        should return equivalent data with the same unique identifier.
        """
        # Serialize to JSON
        json_data = scenario_config.model_dump()
        json_str = json.dumps(json_data, default=str)
        
        # Deserialize back to object
        parsed_data = json.loads(json_str)
        reconstructed = ScenarioConfig.model_validate(parsed_data)
        
        # Verify round trip preserves all data
        assert reconstructed.id == scenario_config.id
        assert reconstructed.name == scenario_config.name
        assert reconstructed.description == scenario_config.description
        assert reconstructed.type == scenario_config.type
        assert reconstructed.base_context == scenario_config.base_context
        assert reconstructed.critical_instructions == scenario_config.critical_instructions
        assert reconstructed.noise_config.ratio == scenario_config.noise_config.ratio
        assert reconstructed.noise_config.types == scenario_config.noise_config.types
        assert reconstructed.noise_config.realism == scenario_config.noise_config.realism
        assert reconstructed.success_criteria.target_accuracy == scenario_config.success_criteria.target_accuracy
        assert reconstructed.domain == scenario_config.domain
    
    @given(simulation_result_strategy())
    @settings(max_examples=50)
    def test_simulation_result_round_trip(self, simulation_result: SimulationResult):
        """
        **Feature: ai-context-failure-simulator, Property 1: Scenario Storage Round Trip**
        **Validates: Requirements 1.1, 1.3**
        
        For any valid simulation result, serializing and then deserializing 
        should return equivalent data.
        """
        # Serialize to JSON
        json_data = simulation_result.model_dump()
        json_str = json.dumps(json_data, default=str)
        
        # Deserialize back to object
        parsed_data = json.loads(json_str)
        reconstructed = SimulationResult.model_validate(parsed_data)
        
        # Verify round trip preserves key data
        assert reconstructed.scenario_id == simulation_result.scenario_id
        assert reconstructed.model_config_used.provider == simulation_result.model_config_used.provider
        assert reconstructed.model_config_used.model_name == simulation_result.model_config_used.model_name
        assert reconstructed.context_stats.total_tokens == simulation_result.context_stats.total_tokens
        assert reconstructed.context_stats.signal_tokens == simulation_result.context_stats.signal_tokens
        assert reconstructed.performance.task_success_rate == simulation_result.performance.task_success_rate
        assert len(reconstructed.agent_responses) == len(simulation_result.agent_responses)
        assert reconstructed.execution_time_ms == simulation_result.execution_time_ms
    
    @given(performance_metrics_strategy())
    @settings(max_examples=50)
    def test_performance_metrics_round_trip(self, performance_metrics: PerformanceMetrics):
        """
        **Feature: ai-context-failure-simulator, Property 1: Scenario Storage Round Trip**
        **Validates: Requirements 1.1, 1.3**
        
        For any valid performance metrics, serializing and then deserializing 
        should return equivalent data.
        """
        # Serialize to JSON
        json_data = performance_metrics.model_dump()
        json_str = json.dumps(json_data, default=str)
        
        # Deserialize back to object
        parsed_data = json.loads(json_str)
        reconstructed = PerformanceMetrics.model_validate(parsed_data)
        
        # Verify round trip preserves all metrics
        assert reconstructed.task_success_rate == performance_metrics.task_success_rate
        assert reconstructed.instruction_following_rate == performance_metrics.instruction_following_rate
        assert reconstructed.conflict_resolution_accuracy == performance_metrics.conflict_resolution_accuracy
        assert reconstructed.pattern_matching_appropriate == performance_metrics.pattern_matching_appropriate
        assert reconstructed.response_quality == performance_metrics.response_quality
        assert reconstructed.context_utilization == performance_metrics.context_utilization
        assert reconstructed.cost_per_task == performance_metrics.cost_per_task
        assert reconstructed.latency_ms == performance_metrics.latency_ms
        assert reconstructed.total_runs == performance_metrics.total_runs
        assert reconstructed.successful_runs == performance_metrics.successful_runs
        assert reconstructed.failed_runs == performance_metrics.failed_runs


class TestDataModelValidation:
    """Unit tests for data model validation edge cases."""
    
    def test_scenario_config_invalid_noise_ratio(self):
        """Test that invalid noise ratios are rejected."""
        with pytest.raises(ValidationError):
            NoiseConfig(ratio=1.5, types=[NoiseType.LOGS], realism=RealismLevel.MEDIUM)
        
        with pytest.raises(ValidationError):
            NoiseConfig(ratio=-0.1, types=[NoiseType.LOGS], realism=RealismLevel.MEDIUM)
    
    def test_performance_metrics_invalid_response_quality(self):
        """Test that invalid response quality scores are rejected."""
        with pytest.raises(ValidationError):
            PerformanceMetrics(
                task_success_rate=0.8,
                instruction_following_rate=0.9,
                conflict_resolution_accuracy=0.7,
                pattern_matching_appropriate=True,
                response_quality=0.5,  # Invalid: below 1.0
                context_utilization=0.6,
                cost_per_task=0.1,
                latency_ms=1000
            )
        
        with pytest.raises(ValidationError):
            PerformanceMetrics(
                task_success_rate=0.8,
                instruction_following_rate=0.9,
                conflict_resolution_accuracy=0.7,
                pattern_matching_appropriate=True,
                response_quality=11.0,  # Invalid: above 10.0
                context_utilization=0.6,
                cost_per_task=0.1,
                latency_ms=1000
            )
    
    def test_model_config_temperature_bounds(self):
        """Test temperature validation bounds."""
        # Valid temperatures
        ModelConfig(provider="openai", model_name="gpt-4", temperature=0.0)
        ModelConfig(provider="openai", model_name="gpt-4", temperature=1.0)
        ModelConfig(provider="openai", model_name="gpt-4", temperature=2.0)
        
        # Invalid temperatures should be caught by Pydantic field validation
        with pytest.raises(ValidationError):
            ModelConfig(provider="openai", model_name="gpt-4", temperature=-0.1)
        
        with pytest.raises(ValidationError):
            ModelConfig(provider="openai", model_name="gpt-4", temperature=2.1)
    
    def test_scenario_config_required_fields(self):
        """Test that required fields are enforced."""
        with pytest.raises(ValidationError):
            ScenarioConfig()  # Missing required fields
        
        # Test with minimal required fields
        minimal_config = ScenarioConfig(
            id="test-id",
            name="Test",
            description="Test description",
            type=ScenarioType.SIGNAL_DROWNING,
            base_context="Test context",
            critical_instructions=["Test instruction"],
            noise_config=NoiseConfig(ratio=0.5, types=[NoiseType.LOGS]),
            success_criteria=SuccessCriteria(target_accuracy=0.8)
        )
        assert minimal_config.id == "test-id"
        assert minimal_config.domain == "general"  # Default value
    
    def test_context_stats_consistency(self):
        """Test that context stats maintain internal consistency."""
        # Valid stats where signal + noise = total
        stats = ContextStats(
            total_tokens=100,
            signal_tokens=30,
            noise_tokens=70,
            signal_ratio=0.3
        )
        assert stats.total_tokens == stats.signal_tokens + stats.noise_tokens
        
        # Test with zero total tokens
        zero_stats = ContextStats(
            total_tokens=0,
            signal_tokens=0,
            noise_tokens=0,
            signal_ratio=0.0
        )
        assert zero_stats.signal_ratio == 0.0