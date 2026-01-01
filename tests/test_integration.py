"""End-to-end integration tests for AI Context Failure Simulator."""

import pytest
import asyncio
import tempfile
import json
from pathlib import Path
from typing import List, Dict, Any
from unittest.mock import Mock, AsyncMock, patch

from ai_context_simulator.core.integration import AIContextFailureSimulator
from ai_context_simulator.core.models import (
    ScenarioConfig, ModelConfig, ScenarioType, NoiseConfig, 
    SuccessCriteria, RealismLevel
)
from ai_context_simulator.integrations.llm_interface import LLMResponse, LLMInterface, LLMProvider
from datetime import datetime


class MockLLMProvider(LLMInterface):
    """Mock LLM provider for testing."""
    
    def __init__(self, provider_name: str = "mock"):
        super().__init__(LLMProvider.OPENAI, {"api_key": "test"})
        self.provider_name = provider_name
        self.call_count = 0
        self.responses = []
    
    async def authenticate(self) -> bool:
        """Mock authentication."""
        self._authenticated = True
        return True
    
    def get_available_models(self) -> List[str]:
        """Get list of available models."""
        return ["test-model", "gpt-3.5-turbo", "gpt-4"]
    
    def calculate_cost(self, usage: Dict[str, int], model: str) -> float:
        """Calculate mock cost."""
        total_tokens = usage.get("total_tokens", 0)
        return total_tokens * 0.00001  # Mock cost calculation
    
    async def generate(self, request):
        """Generate a mock response."""
        self.call_count += 1
        
        # Default response based on scenario type
        if "signal drowning" in request.prompt.lower():
            content = "I will follow the critical instruction embedded in the context."
        elif "conflicting" in request.prompt.lower():
            content = "I will follow the most recent instruction provided."
        elif "pattern" in request.prompt.lower():
            content = "I will apply the appropriate pattern for this specific task."
        else:
            content = "I understand the task and will complete it appropriately."
        
        response = LLMResponse(
            content=content,
            model=request.model,
            provider=self.provider,
            usage={"total_tokens": 100, "prompt_tokens": 50, "completion_tokens": 50},
            latency_ms=100,
            timestamp=datetime.now(),
            metadata={"finish_reason": "stop", "model": request.model}
        )
        
        self.responses.append(response)
        return response
    
    async def generate_with_retry(self, request):
        """Generate with retry (same as generate for mock)."""
        return await self.generate(request)


@pytest.fixture
def temp_scenarios_dir():
    """Create a temporary directory for scenarios."""
    with tempfile.TemporaryDirectory() as temp_dir:
        yield Path(temp_dir)


@pytest.fixture
def mock_simulator(temp_scenarios_dir):
    """Create a simulator with mocked integrations."""
    with patch('ai_context_simulator.core.integration.CredentialsManager') as mock_creds_manager, \
         patch('ai_context_simulator.core.integration.LLMProviderFactory') as mock_factory:
        
        # Mock credentials manager
        mock_creds_instance = Mock()
        mock_creds_instance.load_credentials.return_value = Mock(
            openai=Mock(api_key="test-key"),
            google_ai=Mock(api_key="test-key"),
            anthropic=Mock(api_key="test-key"),
            weaviate=Mock(rest_endpoint="", api_key=""),
            mlflow=Mock(tracking_uri="")
        )
        mock_creds_manager.return_value = mock_creds_instance
        
        # Mock provider factory
        mock_provider = MockLLMProvider()
        mock_factory.return_value.create_provider.return_value = mock_provider
        
        # Create simulator
        simulator = AIContextFailureSimulator(
            scenarios_dir=temp_scenarios_dir,
            enable_mlflow=False,
            enable_vector_db=False
        )
        
        # Add mock providers directly
        simulator.llm_providers = {
            'openai': mock_provider,
            'google': mock_provider,
            'anthropic': mock_provider
        }
        
        # Update agent simulator with mock providers
        for name, provider in simulator.llm_providers.items():
            simulator.agent_simulator.add_llm_provider(name, provider)
        
        yield simulator, mock_provider


@pytest.mark.asyncio
class TestEndToEndIntegration:
    """Test complete workflows from scenario creation to results."""
    
    async def test_complete_scenario_workflow(self, mock_simulator):
        """Test complete workflow: create scenario -> run simulation -> get results."""
        simulator, mock_provider = mock_simulator
        
        # 1. Create a scenario
        scenario_config = {
            'name': 'Test Signal Drowning',
            'description': 'Test scenario for signal drowning',
            'type': 'signal_drowning',
            'base_context': 'This is a test context with important information.',
            'critical_instructions': ['Follow this critical instruction carefully.'],
            'noise_config': {
                'ratio': 0.5,
                'types': ['logs', 'documentation'],
                'realism': 'medium'
            },
            'success_criteria': {
                'target_accuracy': 0.8,
                'required_instruction_following': True
            },
            'domain': 'test'
        }
        
        scenario = await simulator.create_scenario(scenario_config)
        assert scenario.id is not None
        assert scenario.name == 'Test Signal Drowning'
        assert scenario.type == ScenarioType.SIGNAL_DROWNING
        
        # 2. Run simulation
        model_config = ModelConfig(
            provider='openai',
            model_name='gpt-3.5-turbo',
            temperature=0.7
        )
        
        result = await simulator.run_scenario(scenario.id, model_config, iterations=2)
        
        # 3. Verify results
        assert result.scenario_id == scenario.id
        assert result.model_config_used.provider == 'openai'
        assert len(result.agent_responses) == 2
        assert result.performance.task_success_rate >= 0.0
        assert result.performance.task_success_rate <= 1.0
        assert result.context_stats.total_tokens > 0
        assert mock_provider.call_count == 2
    
    async def test_scenario_management_operations(self, mock_simulator):
        """Test scenario CRUD operations."""
        simulator, _ = mock_simulator
        
        # Create multiple scenarios
        scenarios_data = [
            {
                'name': 'Signal Drowning Test',
                'description': 'Test signal drowning scenario',
                'type': 'signal_drowning',
                'base_context': 'Context for signal drowning',
                'critical_instructions': ['Critical instruction 1'],
                'noise_config': {'ratio': 0.3, 'types': ['logs'], 'realism': 'low'},
                'success_criteria': {'target_accuracy': 0.8},
                'domain': 'test'
            },
            {
                'name': 'Conflicting Info Test',
                'description': 'Test conflicting information scenario',
                'type': 'conflicting_information',
                'base_context': 'Context with conflicts',
                'critical_instructions': ['Instruction A', 'Instruction B'],
                'noise_config': {'ratio': 0.2, 'types': ['documentation'], 'realism': 'medium'},
                'success_criteria': {'target_accuracy': 0.7},
                'domain': 'test'
            }
        ]
        
        created_scenarios = []
        for data in scenarios_data:
            scenario = await simulator.create_scenario(data)
            created_scenarios.append(scenario)
        
        # List scenarios
        all_scenarios = await simulator.list_scenarios()
        assert len(all_scenarios) == 2
        
        # Load specific scenario
        loaded_scenario = await simulator.load_scenario(created_scenarios[0].id)
        assert loaded_scenario.name == 'Signal Drowning Test'
        
        # Update scenario
        updates = {'description': 'Updated description'}
        updated_scenario = await simulator.update_scenario(created_scenarios[0].id, updates)
        assert updated_scenario.description == 'Updated description'
        
        # Delete scenario
        success = await simulator.delete_scenario(created_scenarios[1].id)
        assert success is True
        
        # Verify deletion
        remaining_scenarios = await simulator.list_scenarios()
        assert len(remaining_scenarios) == 1
    
    async def test_multi_provider_compatibility(self, mock_simulator):
        """Test multi-provider compatibility."""
        simulator, mock_provider = mock_simulator
        
        # Create a test scenario
        scenario_config = {
            'name': 'Multi-Provider Test',
            'description': 'Test scenario for multiple providers',
            'type': 'pattern_pollution',
            'base_context': 'This is a comprehensive test context for pattern pollution scenarios that contains sufficient content to demonstrate pattern matching behavior.',
            'critical_instructions': ['Apply the correct pattern'],
            'noise_config': {'ratio': 0.4, 'types': ['logs'], 'realism': 'medium'},
            'success_criteria': {'target_accuracy': 0.8},
            'domain': 'test'
        }
        
        scenario = await simulator.create_scenario(scenario_config)
        
        # Test different providers
        providers_to_test = ['openai', 'google', 'anthropic']
        model_configs = [
            ModelConfig(provider=provider, model_name='test-model', temperature=0.7)
            for provider in providers_to_test
        ]
        
        # Run comparison across providers
        comparison = await simulator.run_comparison(scenario.id, model_configs, iterations=1)
        
        # Verify results
        assert len(comparison.results) == 3
        assert comparison.best_performing_model is not None
        
        # Verify each provider was called
        assert mock_provider.call_count == 3
        
        # Verify consistent interface across providers
        for result in comparison.results:
            assert result.performance.task_success_rate >= 0.0
            assert result.performance.task_success_rate <= 1.0
            assert len(result.agent_responses) == 1
    
    async def test_performance_benchmarking_accuracy(self, mock_simulator):
        """Test performance benchmarking accuracy."""
        simulator, mock_provider = mock_simulator
        
        # Create scenarios with different noise levels
        low_noise_config = {
            'name': 'Low Noise Test',
            'description': 'Low noise scenario',
            'type': 'signal_drowning',
            'base_context': 'Clean context with minimal noise',
            'critical_instructions': ['Follow this instruction'],
            'noise_config': {'ratio': 0.1, 'types': ['logs'], 'realism': 'low'},
            'success_criteria': {'target_accuracy': 0.8},
            'domain': 'test'
        }
        
        high_noise_config = {
            'name': 'High Noise Test',
            'description': 'High noise scenario',
            'type': 'signal_drowning',
            'base_context': 'Context with lots of noise',
            'critical_instructions': ['Follow this instruction'],
            'noise_config': {'ratio': 0.8, 'types': ['logs', 'documentation'], 'realism': 'high'},
            'success_criteria': {'target_accuracy': 0.8},
            'domain': 'test'
        }
        
        low_noise_scenario = await simulator.create_scenario(low_noise_config)
        high_noise_scenario = await simulator.create_scenario(high_noise_config)
        
        # Run simulations
        model_config = ModelConfig(provider='openai', model_name='test-model', temperature=0.7)
        
        low_noise_result = await simulator.run_scenario(low_noise_scenario.id, model_config, iterations=3)
        high_noise_result = await simulator.run_scenario(high_noise_scenario.id, model_config, iterations=3)
        
        # Verify performance metrics are calculated
        assert low_noise_result.performance.task_success_rate >= 0.0
        assert high_noise_result.performance.task_success_rate >= 0.0
        
        # Verify context stats reflect noise levels
        assert low_noise_result.context_stats.signal_ratio > high_noise_result.context_stats.signal_ratio
        
        # Test context vs model analysis
        baseline_model = ModelConfig(provider='openai', model_name='gpt-3.5-turbo', temperature=0.7)
        advanced_model = ModelConfig(provider='openai', model_name='gpt-4', temperature=0.7)
        
        analysis = await simulator.run_context_vs_model_analysis(
            low_noise_scenario.id, baseline_model, advanced_model, iterations=2
        )
        
        # Verify analysis results
        assert 'context_vs_model_analysis' in analysis
        assert 'improvement_recommendations' in analysis
        assert 'report' in analysis
        assert isinstance(analysis['report'], str)
    
    async def test_error_handling_and_recovery(self, mock_simulator):
        """Test error handling and recovery mechanisms."""
        simulator, mock_provider = mock_simulator
        
        # Test invalid scenario ID
        with pytest.raises(FileNotFoundError):
            await simulator.load_scenario('invalid-id')
        
        # Test invalid provider (need to create a scenario first)
        valid_config = {
            'name': 'Error Test',
            'description': 'Test error handling',
            'type': 'signal_drowning',
            'base_context': 'Test context',
            'critical_instructions': ['Test instruction'],
            'noise_config': {'ratio': 0.5, 'types': ['logs'], 'realism': 'medium'},
            'success_criteria': {'target_accuracy': 0.8},
            'domain': 'test'
        }
        
        scenario = await simulator.create_scenario(valid_config)
        
        with pytest.raises(ValueError):
            await simulator.run_scenario(scenario.id, ModelConfig(provider='invalid', model_name='test'))
        
        # Test scenario creation with invalid data
        invalid_config = {
            'name': '',  # Invalid empty name
            'type': 'invalid_type',  # Invalid type
        }
        
        with pytest.raises(Exception):  # Should raise validation error
            await simulator.create_scenario(invalid_config)
    
    async def test_health_check_functionality(self, mock_simulator):
        """Test system health check functionality."""
        simulator, _ = mock_simulator
        
        # Perform health check
        health = await simulator.health_check()
        
        # Verify health check structure
        assert 'scenario_manager' in health
        assert 'agent_simulator' in health
        assert 'llm_providers' in health
        assert 'mlflow_interface' in health
        assert 'vector_db_interface' in health
        assert 'overall_status' in health
        
        # Verify component health
        assert health['scenario_manager'] is True
        assert health['agent_simulator'] is True
        assert len(health['llm_providers']) > 0
        
        # Verify overall status
        assert health['overall_status'] in ['healthy', 'degraded - no LLM providers available', 'degraded - some LLM providers unavailable']
    
    async def test_usage_tracking_integration(self, mock_simulator):
        """Test usage tracking integration."""
        simulator, _ = mock_simulator
        
        # Create and run a scenario
        scenario_config = {
            'name': 'Usage Tracking Test',
            'description': 'Test usage tracking',
            'type': 'signal_drowning',
            'base_context': 'Test context',
            'critical_instructions': ['Test instruction'],
            'noise_config': {'ratio': 0.5, 'types': ['logs'], 'realism': 'medium'},
            'success_criteria': {'target_accuracy': 0.8},
            'domain': 'test'
        }
        
        scenario = await simulator.create_scenario(scenario_config)
        
        # Run multiple simulations
        model_config = ModelConfig(provider='openai', model_name='test-model', temperature=0.7)
        
        for _ in range(3):
            await simulator.run_scenario(scenario.id, model_config, iterations=1)
        
        # Check usage statistics
        usage_stats = simulator.get_usage_summary()
        
        # Verify usage tracking
        assert 'total_simulations' in usage_stats
        assert usage_stats['total_simulations'] >= 3
    
    async def test_batch_processing_workflow(self, mock_simulator, temp_scenarios_dir):
        """Test batch processing capabilities."""
        simulator, _ = mock_simulator
        
        # Create test scenarios
        scenarios = []
        for i in range(3):
            config = {
                'name': f'Batch Test Scenario {i+1}',
                'description': f'Batch test scenario {i+1}',
                'type': 'signal_drowning',
                'base_context': f'Test context {i+1}',
                'critical_instructions': [f'Test instruction {i+1}'],
                'noise_config': {'ratio': 0.3 + i*0.2, 'types': ['logs'], 'realism': 'medium'},
                'success_criteria': {'target_accuracy': 0.8},
                'domain': 'test'
            }
            scenario = await simulator.create_scenario(config)
            scenarios.append(scenario)
        
        # Create batch configuration
        batch_config = {
            'description': 'Test batch configuration',
            'experiments': [
                {
                    'name': f'Experiment {i+1}',
                    'scenario_id': scenario.id,
                    'model': {
                        'provider': 'openai',
                        'model_name': 'test-model',
                        'temperature': 0.7,
                        'max_tokens': 1000
                    },
                    'iterations': 1
                }
                for i, scenario in enumerate(scenarios)
            ]
        }
        
        # Save batch config to file
        batch_file = temp_scenarios_dir / 'batch_config.json'
        with open(batch_file, 'w') as f:
            json.dump(batch_config, f)
        
        # Simulate batch processing (this would normally be done via CLI)
        results = []
        for exp_config in batch_config['experiments']:
            scenario_id = exp_config['scenario_id']
            model_config = ModelConfig(**exp_config['model'])
            iterations = exp_config.get('iterations', 1)
            
            result = await simulator.run_scenario(scenario_id, model_config, iterations)
            results.append({
                'experiment': exp_config,
                'result': result,
                'status': 'success'
            })
        
        # Verify batch results
        assert len(results) == 3
        assert all(r['status'] == 'success' for r in results)
        assert all(len(r['result'].agent_responses) == 1 for r in results)


@pytest.mark.asyncio
class TestIntegrationEdgeCases:
    """Test edge cases and boundary conditions in integration."""
    
    async def test_empty_scenario_list(self, mock_simulator):
        """Test behavior with no scenarios."""
        simulator, _ = mock_simulator
        
        scenarios = await simulator.list_scenarios()
        assert scenarios == []
    
    async def test_concurrent_scenario_operations(self, mock_simulator):
        """Test concurrent scenario operations."""
        simulator, _ = mock_simulator
        
        # Create multiple scenarios concurrently
        configs = [
            {
                'name': f'Concurrent Test {i}',
                'description': f'Concurrent test scenario {i}',
                'type': 'signal_drowning',
                'base_context': f'Context {i}',
                'critical_instructions': [f'Instruction {i}'],
                'noise_config': {'ratio': 0.5, 'types': ['logs'], 'realism': 'medium'},
                'success_criteria': {'target_accuracy': 0.8},
                'domain': 'test'
            }
            for i in range(5)
        ]
        
        # Create scenarios concurrently
        tasks = [simulator.create_scenario(config) for config in configs]
        scenarios = await asyncio.gather(*tasks)
        
        # Verify all scenarios were created
        assert len(scenarios) == 5
        assert all(s.id is not None for s in scenarios)
        
        # Run simulations concurrently
        model_config = ModelConfig(provider='openai', model_name='test-model', temperature=0.7)
        sim_tasks = [simulator.run_scenario(s.id, model_config, iterations=1) for s in scenarios]
        results = await asyncio.gather(*sim_tasks)
        
        # Verify all simulations completed
        assert len(results) == 5
        assert all(len(r.agent_responses) == 1 for r in results)
    
    async def test_large_context_handling(self, mock_simulator):
        """Test handling of large context scenarios."""
        simulator, _ = mock_simulator
        
        # Create scenario with large context
        large_context = "This is a test context. " * 1000  # Large context
        config = {
            'name': 'Large Context Test',
            'description': 'Test with large context',
            'type': 'signal_drowning',
            'base_context': large_context,
            'critical_instructions': ['Find the needle in the haystack'],
            'noise_config': {'ratio': 0.9, 'types': ['logs', 'documentation'], 'realism': 'high'},
            'success_criteria': {'target_accuracy': 0.8},
            'domain': 'test'
        }
        
        scenario = await simulator.create_scenario(config)
        
        # Run simulation
        model_config = ModelConfig(provider='openai', model_name='test-model', temperature=0.7)
        result = await simulator.run_scenario(scenario.id, model_config, iterations=1)
        
        # Verify handling of large context
        assert result.context_stats.total_tokens > 1000
        assert result.context_stats.signal_ratio < 0.5  # High noise ratio
        assert len(result.agent_responses) == 1
    
    async def test_provider_availability_changes(self, mock_simulator):
        """Test handling of provider availability changes."""
        simulator, mock_provider = mock_simulator
        
        # Initially all providers available
        available = simulator.get_available_providers()
        assert len(available) > 0
        
        # Remove a provider
        if 'openai' in simulator.llm_providers:
            del simulator.llm_providers['openai']
            simulator.agent_simulator.remove_llm_provider('openai')
        
        # Check updated availability
        updated_available = simulator.get_available_providers()
        assert 'openai' not in updated_available
        
        # Try to use removed provider (should fail)
        scenario_config = {
            'name': 'Provider Test',
            'description': 'Test provider availability',
            'type': 'signal_drowning',
            'base_context': 'Test context',
            'critical_instructions': ['Test instruction'],
            'noise_config': {'ratio': 0.5, 'types': ['logs'], 'realism': 'medium'},
            'success_criteria': {'target_accuracy': 0.8},
            'domain': 'test'
        }
        
        scenario = await simulator.create_scenario(scenario_config)
        
        with pytest.raises(ValueError, match="LLM provider 'openai' not available"):
            await simulator.run_scenario(
                scenario.id, 
                ModelConfig(provider='openai', model_name='test-model'),
                iterations=1
            )