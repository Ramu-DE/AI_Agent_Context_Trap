"""Tests for the web interface functionality."""

import pytest
import asyncio
import json
from unittest.mock import Mock, AsyncMock, patch
from hypothesis import given, strategies as st
from flask import Flask

from src.ai_context_simulator.web.app import DemoWebApp
from src.ai_context_simulator.core.models import (
    ScenarioConfig, ModelConfig, SimulationResult, PerformanceMetrics,
    ScenarioType, NoiseConfig, SuccessCriteria, RealismLevel, NoiseType,
    ContextStats, AgentResponse, FailureAnalysis
)


@pytest.fixture
def demo_app():
    """Create a demo web app for testing."""
    with patch('src.ai_context_simulator.web.app.ScenarioManager') as mock_sm, \
         patch('src.ai_context_simulator.web.app.AgentSimulator') as mock_as, \
         patch('src.ai_context_simulator.web.app.LLMProviderFactory') as mock_factory:
        
        # Mock the scenario manager
        mock_scenario_manager = Mock()
        mock_sm.return_value = mock_scenario_manager
        
        # Mock the agent simulator
        mock_agent_simulator = Mock()
        mock_as.return_value = mock_agent_simulator
        
        # Mock the LLM provider factory
        mock_factory.return_value.create_provider.return_value = Mock()
        
        app = DemoWebApp()
        app.app.config['TESTING'] = True
        
        # Store mocks for access in tests
        app._mock_scenario_manager = mock_scenario_manager
        app._mock_agent_simulator = mock_agent_simulator
        
        return app


@pytest.fixture
def client(demo_app):
    """Create a test client."""
    return demo_app.app.test_client()


@pytest.fixture
def sample_scenario():
    """Create a sample scenario for testing."""
    return ScenarioConfig(
        id="test-scenario-1",
        name="Test Signal Drowning",
        description="A test scenario for signal drowning",
        type=ScenarioType.SIGNAL_DROWNING,
        base_context="This is the base context for testing.",
        critical_instructions=["Follow this instruction carefully", "Remember to do this task"],
        noise_config=NoiseConfig(
            ratio=0.5,
            types=[NoiseType.LOGS, NoiseType.DOCUMENTATION],
            realism=RealismLevel.MEDIUM
        ),
        success_criteria=SuccessCriteria(
            target_accuracy=0.8,
            required_instruction_following=True
        ),
        domain="testing"
    )


@pytest.fixture
def sample_model_config():
    """Create a sample model configuration."""
    return ModelConfig(
        provider="openai",
        model_name="gpt-3.5-turbo",
        temperature=0.7,
        max_tokens=1000
    )


@pytest.fixture
def sample_simulation_result(sample_scenario, sample_model_config):
    """Create a sample simulation result."""
    return SimulationResult(
        scenario_id=sample_scenario.id,
        model_config_used=sample_model_config,
        context_stats=ContextStats(
            total_tokens=1000,
            signal_tokens=500,
            noise_tokens=500,
            signal_ratio=0.5,
            conflict_count=0,
            instruction_positions=[1, 2]
        ),
        performance=PerformanceMetrics(
            task_success_rate=0.8,
            instruction_following_rate=0.9,
            conflict_resolution_accuracy=1.0,
            pattern_matching_appropriate=True,
            response_quality=7.5,
            context_utilization=0.7,
            cost_per_task=0.01,
            latency_ms=1500,
            total_runs=1,
            successful_runs=1,
            failed_runs=0
        ),
        agent_responses=[
            AgentResponse(
                content="This is a test response from the agent.",
                model_config_used=sample_model_config,
                latency_ms=1500,
                token_count=50,
                finish_reason="stop"
            )
        ],
        failure_analysis=FailureAnalysis(
            instruction_followed={"Follow this instruction carefully": True},
            conflicts_resolved={},
            pattern_matching_appropriate=True,
            failure_categories=[],
            confidence_score=0.9
        ),
        execution_time_ms=2000,
        context_content="Generated context content for testing"
    )


class TestWebInterfacePropertyTests:
    """Property-based tests for web interface functionality."""
    
    @given(
        noise_ratio=st.floats(min_value=0.0, max_value=1.0),
        iterations=st.integers(min_value=1, max_value=5),
        temperature=st.floats(min_value=0.0, max_value=2.0)
    )
    def test_real_time_parameter_impact(self, demo_app, client, sample_scenario, 
                                      sample_model_config, sample_simulation_result,
                                      noise_ratio, iterations, temperature):
        """
        Property 15: Real-time Parameter Impact
        For any parameter adjustment during demonstration, the impact on performance 
        metrics should be immediately reflected in the results.
        **Validates: Requirements 6.2, 6.3**
        """
        # Setup mocks
        demo_app._mock_scenario_manager.load_scenario = AsyncMock(return_value=sample_scenario)
        demo_app._mock_scenario_manager.update_scenario = AsyncMock(return_value=sample_scenario)
        
        # Create expected result with adjusted parameters
        adjusted_result = sample_simulation_result.model_copy()
        adjusted_result.context_stats.signal_ratio = 1.0 - noise_ratio
        adjusted_result.context_stats.noise_tokens = int(1000 * noise_ratio)
        adjusted_result.context_stats.signal_tokens = int(1000 * (1.0 - noise_ratio))
        
        # Simulate performance impact based on noise ratio
        # Higher noise should generally reduce performance
        performance_impact = max(0.1, 1.0 - noise_ratio)
        adjusted_result.performance.task_success_rate = min(1.0, 0.5 + (performance_impact * 0.5))
        adjusted_result.performance.instruction_following_rate = min(1.0, 0.6 + (performance_impact * 0.4))
        
        demo_app._mock_agent_simulator.run_scenario = AsyncMock(return_value=adjusted_result)
        
        # Test parameter adjustment with real-time simulation
        response = client.post('/api/parameters/adjust', 
                             json={
                                 'scenario_id': sample_scenario.id,
                                 'updates': {
                                     'noise_config': {
                                         'ratio': noise_ratio,
                                         'types': ['logs', 'documentation'],
                                         'realism': 'medium'
                                     }
                                 },
                                 'run_simulation': True,
                                 'model_config': {
                                     'provider': sample_model_config.provider,
                                     'model_name': sample_model_config.model_name,
                                     'temperature': temperature,
                                     'max_tokens': 1000
                                 }
                             })
        
        assert response.status_code == 200
        data = response.get_json()
        assert data['success'] is True
        
        # Verify that parameter changes are reflected in the scenario
        assert 'scenario' in data
        
        # Verify that simulation results are included when run_simulation=True
        if 'simulation_result' in data:
            result = data['simulation_result']
            
            # Property: Parameter changes should immediately impact performance metrics
            assert 'performance' in result
            performance = result['performance']
            
            # The performance should reflect the parameter changes
            # Higher noise ratio should generally correlate with lower performance
            if noise_ratio > 0.7:
                # High noise should result in lower performance
                assert performance['task_success_rate'] <= 0.8
            elif noise_ratio < 0.3:
                # Low noise should result in higher performance
                assert performance['task_success_rate'] >= 0.6
            
            # Context stats should reflect the noise ratio
            if 'context_stats' in result:
                context_stats = result['context_stats']
                expected_signal_ratio = 1.0 - noise_ratio
                actual_signal_ratio = context_stats['signal_ratio']
                
                # Allow for some tolerance in the ratio calculation
                assert abs(actual_signal_ratio - expected_signal_ratio) <= 0.1
        
        # Verify that the scenario manager was called to update the scenario
        demo_app._mock_scenario_manager.update_scenario.assert_called_once()
        
        # If simulation was requested, verify agent simulator was called
        if 'simulation_result' in data:
            demo_app._mock_agent_simulator.run_scenario.assert_called_once()
    
    @given(
        scenario_updates=st.dictionaries(
            keys=st.sampled_from(['name', 'description', 'domain']),
            values=st.text(min_size=1, max_size=100),
            min_size=1,
            max_size=3
        )
    )
    def test_parameter_adjustment_consistency(self, demo_app, client, sample_scenario,
                                            scenario_updates):
        """
        Property: Parameter adjustments should be consistently applied and retrievable.
        For any set of parameter updates, the adjusted scenario should reflect all changes.
        **Validates: Requirements 6.2**
        """
        # Create updated scenario with changes
        updated_scenario = sample_scenario.model_copy()
        for key, value in scenario_updates.items():
            setattr(updated_scenario, key, value)
        
        demo_app._mock_scenario_manager.load_scenario = AsyncMock(return_value=sample_scenario)
        demo_app._mock_scenario_manager.update_scenario = AsyncMock(return_value=updated_scenario)
        
        # Test parameter adjustment
        response = client.post('/api/parameters/adjust',
                             json={
                                 'scenario_id': sample_scenario.id,
                                 'updates': scenario_updates,
                                 'run_simulation': False
                             })
        
        assert response.status_code == 200
        data = response.get_json()
        assert data['success'] is True
        
        # Verify that all updates are reflected in the returned scenario
        returned_scenario = data['scenario']
        for key, expected_value in scenario_updates.items():
            assert returned_scenario[key] == expected_value
        
        # Verify that the scenario manager was called with the correct updates
        demo_app._mock_scenario_manager.update_scenario.assert_called_once_with(
            sample_scenario.id, scenario_updates
        )
    
    @given(
        model_configs=st.lists(
            st.fixed_dictionaries({
                'provider': st.sampled_from(['openai', 'anthropic', 'google']),
                'model_name': st.text(min_size=1, max_size=50),
                'temperature': st.floats(min_value=0.0, max_value=2.0),
                'max_tokens': st.integers(min_value=100, max_value=4000)
            }),
            min_size=1,
            max_size=3
        )
    )
    def test_real_time_model_switching_consistency(self, demo_app, client, sample_scenario,
                                                 sample_simulation_result, model_configs):
        """
        Property: Real-time model switching should maintain scenario consistency.
        For any model configuration changes, the scenario parameters should remain 
        unchanged while only the model-specific results change.
        **Validates: Requirements 6.3**
        """
        demo_app._mock_scenario_manager.load_scenario = AsyncMock(return_value=sample_scenario)
        
        # Create different results for different models
        results = []
        for i, model_config in enumerate(model_configs):
            result = sample_simulation_result.model_copy()
            result.model_config_used = ModelConfig(**model_config)
            # Simulate different performance for different models
            result.performance.task_success_rate = min(1.0, 0.5 + (i * 0.1))
            result.performance.latency_ms = 1000 + (i * 200)
            results.append(result)
        
        demo_app._mock_agent_simulator.run_scenario = AsyncMock(side_effect=results)
        
        original_scenario_data = sample_scenario.model_dump()
        
        # Test multiple model switches
        for i, model_config in enumerate(model_configs):
            response = client.post('/api/parameters/adjust',
                                 json={
                                     'scenario_id': sample_scenario.id,
                                     'updates': {},  # No scenario updates
                                     'run_simulation': True,
                                     'model_config': model_config
                                 })
            
            assert response.status_code == 200
            data = response.get_json()
            assert data['success'] is True
            
            # Property: Scenario parameters should remain consistent across model switches
            returned_scenario = data['scenario']
            
            # Core scenario properties should not change
            assert returned_scenario['id'] == original_scenario_data['id']
            assert returned_scenario['name'] == original_scenario_data['name']
            assert returned_scenario['type'] == original_scenario_data['type']
            assert returned_scenario['base_context'] == original_scenario_data['base_context']
            assert returned_scenario['critical_instructions'] == original_scenario_data['critical_instructions']
            
            # Only simulation results should reflect the model change
            if 'simulation_result' in data:
                result = data['simulation_result']
                result_model = result['model_config_used']
                
                # Verify the correct model was used
                assert result_model['provider'] == model_config['provider']
                assert result_model['model_name'] == model_config['model_name']
                assert abs(result_model['temperature'] - model_config['temperature']) < 0.01
    
    def test_context_preview_parameter_sensitivity(self, demo_app, client, sample_scenario):
        """
        Property: Context preview should immediately reflect parameter changes.
        For any parameter adjustment, the context preview should show the updated content.
        **Validates: Requirements 6.2**
        """
        # Mock context generation
        def mock_generate_context(scenario):
            noise_ratio = scenario.noise_config.ratio
            total_tokens = 1000
            noise_tokens = int(total_tokens * noise_ratio)
            signal_tokens = total_tokens - noise_tokens
            
            context_content = f"Signal content here. Noise ratio: {noise_ratio}"
            if noise_ratio > 0.5:
                context_content += " [LOG] Lots of noise content here [LOG] More noise"
            
            context_stats = ContextStats(
                total_tokens=total_tokens,
                signal_tokens=signal_tokens,
                noise_tokens=noise_tokens,
                signal_ratio=signal_tokens / total_tokens,
                conflict_count=0,
                instruction_positions=[1, 2]
            )
            
            return context_content, context_stats
        
        demo_app._mock_agent_simulator._generate_scenario_context = AsyncMock(
            side_effect=lambda scenario: mock_generate_context(scenario)
        )
        
        # Test with different noise ratios
        noise_ratios = [0.1, 0.5, 0.9]
        
        for noise_ratio in noise_ratios:
            # Update scenario with new noise ratio
            updated_scenario = sample_scenario.model_copy()
            updated_scenario.noise_config.ratio = noise_ratio
            
            response = client.post('/api/context/preview',
                                 json={'scenario': updated_scenario.model_dump()})
            
            assert response.status_code == 200
            data = response.get_json()
            assert data['success'] is True
            
            # Property: Context stats should reflect the parameter changes
            context_stats = data['context_stats']
            expected_signal_ratio = 1.0 - noise_ratio
            actual_signal_ratio = context_stats['signal_ratio']
            
            # Allow for small tolerance due to integer rounding
            assert abs(actual_signal_ratio - expected_signal_ratio) <= 0.01
            
            # Context content should reflect noise level
            context_content = data['context_content']
            if noise_ratio > 0.5:
                assert '[LOG]' in context_content  # Should contain noise markers
            
            assert f"Noise ratio: {noise_ratio}" in context_content


class TestWebInterfaceIntegrationTests:
    """Integration tests for end-to-end web interface workflows."""
    
    def test_end_to_end_demonstration_workflow(self, demo_app, client, sample_scenario, 
                                             sample_model_config, sample_simulation_result):
        """
        Test complete demonstration workflow from scenario selection to results.
        **Validates: Requirements 6.2, 6.3**
        """
        # Setup mocks for the complete workflow
        demo_app._mock_scenario_manager.list_scenarios = AsyncMock(return_value=[sample_scenario])
        demo_app._mock_scenario_manager.load_scenario = AsyncMock(return_value=sample_scenario)
        demo_app._mock_agent_simulator.run_scenario = AsyncMock(return_value=sample_simulation_result)
        demo_app._mock_agent_simulator._generate_scenario_context = AsyncMock(
            return_value=(sample_simulation_result.context_content, sample_simulation_result.context_stats)
        )
        
        # Step 1: Load scenarios
        response = client.get('/api/scenarios')
        assert response.status_code == 200
        scenarios_data = response.get_json()
        assert scenarios_data['success'] is True
        assert len(scenarios_data['scenarios']) == 1
        
        # Step 2: Preview context
        scenario_dict = sample_scenario.model_dump()
        # Convert datetime objects to ISO format strings
        scenario_dict['created_at'] = sample_scenario.created_at.isoformat()
        scenario_dict['updated_at'] = sample_scenario.updated_at.isoformat()
        
        response = client.post('/api/context/preview', 
                             json={'scenario': scenario_dict})
        assert response.status_code == 200
        context_data = response.get_json()
        assert context_data['success'] is True
        assert 'context_content' in context_data
        assert 'context_stats' in context_data
        
        # Step 3: Run simulation
        response = client.post('/api/simulate', json={
            'scenario_id': sample_scenario.id,
            'model_config': sample_model_config.model_dump(),
            'iterations': 1
        })
        assert response.status_code == 200
        simulation_data = response.get_json()
        assert simulation_data['success'] is True
        assert 'result' in simulation_data
        
        # Verify the complete workflow executed successfully
        result = simulation_data['result']
        assert result['scenario_id'] == sample_scenario.id
        assert 'performance' in result
        assert 'agent_responses' in result
        
        # Verify all mocks were called in the correct sequence
        demo_app._mock_scenario_manager.list_scenarios.assert_called_once()
        demo_app._mock_agent_simulator._generate_scenario_context.assert_called_once()
        demo_app._mock_scenario_manager.load_scenario.assert_called_once_with(sample_scenario.id)
        demo_app._mock_agent_simulator.run_scenario.assert_called_once()
    
    def test_parameter_adjustment_and_result_updates(self, demo_app, client, sample_scenario,
                                                   sample_model_config, sample_simulation_result):
        """
        Test parameter adjustment workflow with immediate result updates.
        **Validates: Requirements 6.2, 6.3**
        """
        # Setup mocks
        demo_app._mock_scenario_manager.load_scenario = AsyncMock(return_value=sample_scenario)
        demo_app._mock_scenario_manager.update_scenario = AsyncMock(return_value=sample_scenario)
        demo_app._mock_agent_simulator.run_scenario = AsyncMock(return_value=sample_simulation_result)
        
        # Test parameter adjustment workflow
        parameter_updates = {
            'noise_config': {
                'ratio': 0.8,
                'types': ['logs', 'documentation'],
                'realism': 'high'
            }
        }
        
        # Step 1: Adjust parameters without simulation
        response = client.post('/api/parameters/adjust', json={
            'scenario_id': sample_scenario.id,
            'updates': parameter_updates,
            'run_simulation': False
        })
        
        assert response.status_code == 200
        data = response.get_json()
        assert data['success'] is True
        assert 'scenario' in data
        assert 'simulation_result' not in data  # Should not run simulation
        
        # Step 2: Adjust parameters with immediate simulation
        response = client.post('/api/parameters/adjust', json={
            'scenario_id': sample_scenario.id,
            'updates': parameter_updates,
            'run_simulation': True,
            'model_config': sample_model_config.model_dump()
        })
        
        assert response.status_code == 200
        data = response.get_json()
        assert data['success'] is True
        assert 'scenario' in data
        assert 'simulation_result' in data  # Should include simulation results
        
        # Verify simulation results are included
        simulation_result = data['simulation_result']
        assert 'performance' in simulation_result
        assert 'context_stats' in simulation_result
        
        # Verify both scenario update and simulation were called
        assert demo_app._mock_scenario_manager.update_scenario.call_count == 2
        demo_app._mock_agent_simulator.run_scenario.assert_called_once()
    
    def test_model_comparison_workflow(self, demo_app, client, sample_scenario, sample_simulation_result):
        """
        Test complete model comparison workflow.
        **Validates: Requirements 6.2, 6.3**
        """
        # Setup mocks
        demo_app._mock_scenario_manager.load_scenario = AsyncMock(return_value=sample_scenario)
        
        # Create multiple simulation results for different models
        model_configs = [
            {'provider': 'openai', 'model_name': 'gpt-3.5-turbo'},
            {'provider': 'anthropic', 'model_name': 'claude-3-5-sonnet-20241022'},
            {'provider': 'google', 'model_name': 'gemini-pro'}
        ]
        
        # Create different results for each model
        results = []
        for i, model_config in enumerate(model_configs):
            result = sample_simulation_result.model_copy()
            result.model_config_used = ModelConfig(**model_config, temperature=0.7, max_tokens=1000)
            # Simulate different performance
            result.performance.task_success_rate = 0.6 + (i * 0.1)
            result.performance.latency_ms = 1000 + (i * 200)
            results.append(result)
        
        # Mock comparison result
        comparison_result = ComparisonResult(
            scenario_id=sample_scenario.id,
            results=results,
            comparison_metrics={'model_count': len(results)},
            best_performing_model=f"{results[-1].model_config_used.provider}:{results[-1].model_config_used.model_name}",
            performance_improvements={'test': 0.1}
        )
        
        demo_app._mock_agent_simulator.run_comparison = AsyncMock(return_value=comparison_result)
        
        # Test comparison workflow
        response = client.post('/api/compare', json={
            'scenario_id': sample_scenario.id,
            'model_configs': [
                {**config, 'temperature': 0.7, 'max_tokens': 1000} 
                for config in model_configs
            ],
            'iterations': 1
        })
        
        assert response.status_code == 200
        data = response.get_json()
        assert data['success'] is True
        assert 'result' in data
        
        # Verify comparison results structure
        result = data['result']
        assert result['scenario_id'] == sample_scenario.id
        assert 'results' in result
        assert len(result['results']) == len(model_configs)
        assert 'best_performing_model' in result
        assert 'comparison_metrics' in result
        
        # Verify each model result has required fields
        for model_result in result['results']:
            assert 'model_config_used' in model_result
            assert 'performance' in model_result
            assert 'agent_responses' in model_result
        
        # Verify the comparison was called correctly
        demo_app._mock_agent_simulator.run_comparison.assert_called_once()
        call_args = demo_app._mock_agent_simulator.run_comparison.call_args
        assert call_args[0][0].id == sample_scenario.id  # scenario
        assert len(call_args[0][1]) == len(model_configs)  # models
        assert call_args[0][2] == 1  # iterations
    
    def test_error_handling_in_workflows(self, demo_app, client, sample_scenario):
        """
        Test error handling throughout the demonstration workflow.
        **Validates: Requirements 6.2, 6.3**
        """
        # Test scenario not found error
        demo_app._mock_scenario_manager.load_scenario = AsyncMock(
            side_effect=FileNotFoundError("Scenario not found")
        )
        
        response = client.get('/api/scenarios/non-existent')
        assert response.status_code == 404
        data = response.get_json()
        assert data['success'] is False
        assert 'error' in data
        
        # Test simulation error handling
        demo_app._mock_scenario_manager.load_scenario = AsyncMock(return_value=sample_scenario)
        demo_app._mock_agent_simulator.run_scenario = AsyncMock(
            side_effect=Exception("Simulation failed")
        )
        
        response = client.post('/api/simulate', json={
            'scenario_id': sample_scenario.id,
            'model_config': {
                'provider': 'openai',
                'model_name': 'gpt-3.5-turbo',
                'temperature': 0.7,
                'max_tokens': 1000
            },
            'iterations': 1
        })
        
        assert response.status_code == 500
        data = response.get_json()
        assert data['success'] is False
        assert 'error' in data
        assert 'Simulation failed' in data['error']
        
        # Test parameter adjustment error handling
        demo_app._mock_scenario_manager.update_scenario = AsyncMock(
            side_effect=ValueError("Invalid parameter")
        )
        
        response = client.post('/api/parameters/adjust', json={
            'scenario_id': sample_scenario.id,
            'updates': {'invalid_field': 'invalid_value'},
            'run_simulation': False
        })
        
        assert response.status_code == 500
        data = response.get_json()
        assert data['success'] is False
        assert 'error' in data
    
    def test_context_preview_integration(self, demo_app, client, sample_scenario):
        """
        Test context preview integration with different scenario types.
        **Validates: Requirements 6.2**
        """
        # Test context preview for different scenario types
        scenario_types = ['signal_drowning', 'conflicting_information', 'pattern_pollution']
        
        for scenario_type in scenario_types:
            # Create scenario of specific type
            test_scenario = sample_scenario.model_copy()
            test_scenario.type = scenario_type
            
            # Mock context generation with type-specific content
            context_content = f"Generated context for {scenario_type} scenario"
            context_stats = ContextStats(
                total_tokens=1000,
                signal_tokens=500,
                noise_tokens=500,
                signal_ratio=0.5,
                conflict_count=2 if scenario_type == 'conflicting_information' else 0,
                instruction_positions=[1, 2]
            )
            
            demo_app._mock_agent_simulator._generate_scenario_context = AsyncMock(
                return_value=(context_content, context_stats)
            )
            
            # Convert scenario to dict with proper datetime serialization
            scenario_dict = test_scenario.model_dump()
            scenario_dict['created_at'] = test_scenario.created_at.isoformat()
            scenario_dict['updated_at'] = test_scenario.updated_at.isoformat()
            
            # Test context preview
            response = client.post('/api/context/preview', 
                                 json={'scenario': scenario_dict})
            
            assert response.status_code == 200
            data = response.get_json()
            assert data['success'] is True
            assert data['context_content'] == context_content
            assert data['context_stats']['total_tokens'] == 1000
            assert data['context_stats']['signal_ratio'] == 0.5
            
            # Verify conflict count is correct for conflicting information scenarios
            if scenario_type == 'conflicting_information':
                assert data['context_stats']['conflict_count'] == 2
            else:
                assert data['context_stats']['conflict_count'] == 0
    
    def test_real_time_updates_integration(self, demo_app, client, sample_scenario, 
                                         sample_model_config, sample_simulation_result):
        """
        Test real-time parameter updates with immediate feedback.
        **Validates: Requirements 6.2, 6.3**
        """
        # Setup mocks
        demo_app._mock_scenario_manager.load_scenario = AsyncMock(return_value=sample_scenario)
        demo_app._mock_scenario_manager.update_scenario = AsyncMock(return_value=sample_scenario)
        
        # Test multiple rapid parameter updates
        noise_ratios = [0.1, 0.3, 0.5, 0.7, 0.9]
        
        for noise_ratio in noise_ratios:
            # Create adjusted result based on noise ratio
            adjusted_result = sample_simulation_result.model_copy()
            adjusted_result.context_stats.signal_ratio = 1.0 - noise_ratio
            adjusted_result.context_stats.noise_tokens = int(1000 * noise_ratio)
            adjusted_result.context_stats.signal_tokens = int(1000 * (1.0 - noise_ratio))
            
            # Simulate performance impact
            performance_impact = max(0.1, 1.0 - noise_ratio)
            adjusted_result.performance.task_success_rate = min(1.0, 0.5 + (performance_impact * 0.5))
            
            demo_app._mock_agent_simulator.run_scenario = AsyncMock(return_value=adjusted_result)
            
            # Test real-time parameter adjustment
            response = client.post('/api/parameters/adjust', json={
                'scenario_id': sample_scenario.id,
                'updates': {
                    'noise_config': {
                        'ratio': noise_ratio,
                        'types': ['logs', 'documentation'],
                        'realism': 'medium'
                    }
                },
                'run_simulation': True,
                'model_config': sample_model_config.model_dump()
            })
            
            assert response.status_code == 200
            data = response.get_json()
            assert data['success'] is True
            
            # Verify immediate impact is reflected
            if 'simulation_result' in data:
                result = data['simulation_result']
                context_stats = result['context_stats']
                
                # Check that context stats reflect the parameter change
                expected_signal_ratio = 1.0 - noise_ratio
                actual_signal_ratio = context_stats['signal_ratio']
                assert abs(actual_signal_ratio - expected_signal_ratio) <= 0.1
                
                # Check that performance reflects the change
                performance = result['performance']
                if noise_ratio > 0.7:
                    assert performance['task_success_rate'] <= 0.8
                elif noise_ratio < 0.3:
                    assert performance['task_success_rate'] >= 0.6
        
        # Verify all updates were processed
        assert demo_app._mock_scenario_manager.update_scenario.call_count == len(noise_ratios)
        assert demo_app._mock_agent_simulator.run_scenario.call_count == len(noise_ratios)


class TestWebInterfaceUnitTests:
    """Unit tests for specific web interface functionality."""
    
    def test_scenario_list_endpoint(self, demo_app, client, sample_scenario):
        """Test the scenario listing endpoint."""
        demo_app._mock_scenario_manager.list_scenarios = AsyncMock(return_value=[sample_scenario])
        
        response = client.get('/api/scenarios')
        assert response.status_code == 200
        
        data = response.get_json()
        assert data['success'] is True
        assert len(data['scenarios']) == 1
        assert data['scenarios'][0]['id'] == sample_scenario.id
    
    def test_scenario_creation_endpoint(self, demo_app, client, sample_scenario):
        """Test the scenario creation endpoint."""
        demo_app._mock_scenario_manager.create_scenario = AsyncMock(return_value=sample_scenario)
        
        scenario_data = sample_scenario.model_dump()
        response = client.post('/api/scenarios', json=scenario_data)
        
        assert response.status_code == 200
        data = response.get_json()
        assert data['success'] is True
        assert data['scenario']['id'] == sample_scenario.id
    
    def test_simulation_endpoint(self, demo_app, client, sample_scenario, 
                               sample_model_config, sample_simulation_result):
        """Test the simulation execution endpoint."""
        demo_app._mock_scenario_manager.load_scenario = AsyncMock(return_value=sample_scenario)
        demo_app._mock_agent_simulator.run_scenario = AsyncMock(return_value=sample_simulation_result)
        
        response = client.post('/api/simulate', json={
            'scenario_id': sample_scenario.id,
            'model_config': sample_model_config.model_dump(),
            'iterations': 1
        })
        
        assert response.status_code == 200
        data = response.get_json()
        assert data['success'] is True
        assert data['result']['scenario_id'] == sample_scenario.id
    
    def test_error_handling(self, demo_app, client):
        """Test error handling in API endpoints."""
        # Test with non-existent scenario
        response = client.get('/api/scenarios/non-existent')
        assert response.status_code == 404
        
        data = response.get_json()
        assert data['success'] is False
        assert 'error' in data
    
    def test_models_endpoint(self, demo_app, client):
        """Test the models listing endpoint."""
        # Mock available providers
        demo_app._mock_agent_simulator.get_available_providers.return_value = ['openai', 'anthropic']
        
        response = client.get('/api/models')
        assert response.status_code == 200
        
        data = response.get_json()
        assert data['success'] is True
        assert len(data['models']) > 0
        
        # Check that models have required fields
        for model in data['models']:
            assert 'provider' in model
            assert 'model_name' in model
            assert 'display_name' in model