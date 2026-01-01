"""Property-based tests for ScenarioManager."""

import asyncio
import json
import tempfile
import shutil
from pathlib import Path
from typing import List

import pytest
from hypothesis import given, strategies as st, settings, HealthCheck
from hypothesis.strategies import composite

from src.ai_context_simulator.core.scenario_manager import ScenarioManager
from src.ai_context_simulator.core.models import ScenarioConfig, ScenarioType, NoiseConfig, SuccessCriteria, NoiseType, RealismLevel


@composite
def scenario_config_dict_strategy(draw):
    """Generate valid scenario configuration dictionaries."""
    scenario_type = draw(st.sampled_from([t.value for t in ScenarioType]))
    
    # Base configuration
    base_config = {
        'name': draw(st.text(alphabet=st.characters(whitelist_categories=('Lu', 'Ll', 'Nd', 'Pc')), min_size=1, max_size=50)),
        'description': draw(st.text(alphabet=st.characters(whitelist_categories=('Lu', 'Ll', 'Nd', 'Pc', 'Zs')), min_size=1, max_size=200)),
        'type': scenario_type,
        'domain': draw(st.text(alphabet=st.characters(whitelist_categories=('Lu', 'Ll', 'Nd', 'Pc')), min_size=1, max_size=20))
    }
    
    # Type-specific configuration
    if scenario_type == ScenarioType.SIGNAL_DROWNING.value:
        base_config.update({
            'base_context': draw(st.text(alphabet=st.characters(whitelist_categories=('Lu', 'Ll', 'Nd', 'Pc', 'Zs')), min_size=10, max_size=500)),
            'critical_instructions': draw(st.lists(st.text(alphabet=st.characters(whitelist_categories=('Lu', 'Ll', 'Nd', 'Pc', 'Zs')), min_size=5, max_size=100), min_size=1, max_size=3)),
            'noise_config': {
                'ratio': draw(st.floats(min_value=0.1, max_value=1.0, allow_nan=False, allow_infinity=False)),  # Must be > 0
                'types': draw(st.lists(st.sampled_from([t.value for t in NoiseType]), min_size=1, max_size=3)),
                'realism': draw(st.sampled_from([r.value for r in RealismLevel]))
            },
            'success_criteria': {
                'target_accuracy': draw(st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False)),
                'required_instruction_following': draw(st.booleans()),
                'max_response_time_ms': draw(st.one_of(st.none(), st.integers(min_value=1, max_value=60000))),
                'custom_metrics': draw(st.dictionaries(st.text(alphabet=st.characters(whitelist_categories=('Lu', 'Ll', 'Nd', 'Pc')), min_size=1), st.one_of(st.integers(), st.floats(allow_nan=False, allow_infinity=False), st.text())))
            }
        })
    elif scenario_type == ScenarioType.CONFLICTING_INFORMATION.value:
        base_config.update({
            'base_context': draw(st.text(alphabet=st.characters(whitelist_categories=('Lu', 'Ll', 'Nd', 'Pc', 'Zs')), min_size=10, max_size=500)),
            'critical_instructions': draw(st.lists(st.text(alphabet=st.characters(whitelist_categories=('Lu', 'Ll', 'Nd', 'Pc', 'Zs')), min_size=5, max_size=100), min_size=2, max_size=5)),  # Must have >= 2
            'noise_config': {
                'ratio': draw(st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False)),
                'types': draw(st.lists(st.sampled_from([t.value for t in NoiseType]), min_size=1, max_size=3)),
                'realism': draw(st.sampled_from([r.value for r in RealismLevel]))
            },
            'success_criteria': {
                'target_accuracy': draw(st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False)),
                'required_instruction_following': draw(st.booleans()),
                'max_response_time_ms': draw(st.one_of(st.none(), st.integers(min_value=1, max_value=60000))),
                'custom_metrics': draw(st.dictionaries(st.text(alphabet=st.characters(whitelist_categories=('Lu', 'Ll', 'Nd', 'Pc')), min_size=1), st.one_of(st.integers(), st.floats(allow_nan=False, allow_infinity=False), st.text())))
            }
        })
    elif scenario_type == ScenarioType.PATTERN_POLLUTION.value:
        base_config.update({
            'base_context': draw(st.text(alphabet=st.characters(whitelist_categories=('Lu', 'Ll', 'Nd', 'Pc', 'Zs')), min_size=50, max_size=500)),  # Must be >= 50 characters
            'critical_instructions': draw(st.lists(st.text(alphabet=st.characters(whitelist_categories=('Lu', 'Ll', 'Nd', 'Pc', 'Zs')), min_size=5, max_size=100), min_size=1, max_size=3)),
            'noise_config': {
                'ratio': draw(st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False)),
                'types': draw(st.lists(st.sampled_from([t.value for t in NoiseType]), min_size=1, max_size=3)),
                'realism': draw(st.sampled_from([r.value for r in RealismLevel]))
            },
            'success_criteria': {
                'target_accuracy': draw(st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False)),
                'required_instruction_following': draw(st.booleans()),
                'max_response_time_ms': draw(st.one_of(st.none(), st.integers(min_value=1, max_value=60000))),
                'custom_metrics': draw(st.dictionaries(st.text(alphabet=st.characters(whitelist_categories=('Lu', 'Ll', 'Nd', 'Pc')), min_size=1), st.one_of(st.integers(), st.floats(allow_nan=False, allow_infinity=False), st.text())))
            }
        })
    
    return base_config


@composite
def scenario_update_dict_strategy(draw):
    """Generate valid scenario update dictionaries."""
    updates = {}
    
    # Randomly include some fields to update (but avoid type-specific fields that could break validation)
    if draw(st.booleans()):
        updates['name'] = draw(st.text(alphabet=st.characters(whitelist_categories=('Lu', 'Ll', 'Nd', 'Pc')), min_size=1, max_size=50))
    if draw(st.booleans()):
        updates['description'] = draw(st.text(alphabet=st.characters(whitelist_categories=('Lu', 'Ll', 'Nd', 'Pc', 'Zs')), min_size=1, max_size=200))
    if draw(st.booleans()):
        updates['domain'] = draw(st.text(alphabet=st.characters(whitelist_categories=('Lu', 'Ll', 'Nd', 'Pc')), min_size=1, max_size=20))
    
    # Ensure at least one field is updated
    if not updates:
        updates['name'] = draw(st.text(alphabet=st.characters(whitelist_categories=('Lu', 'Ll', 'Nd', 'Pc')), min_size=1, max_size=50))
    
    return updates


class TestScenarioManagerProperties:
    """Property-based tests for ScenarioManager functionality."""
    
    @given(st.lists(scenario_config_dict_strategy(), min_size=1, max_size=5))
    @settings(suppress_health_check=[HealthCheck.too_slow], max_examples=20)
    def test_scenario_listing_completeness(self, scenario_configs: List[dict]):
        """
        **Feature: ai-context-failure-simulator, Property 2: Scenario Listing Completeness**
        **Validates: Requirements 1.2**
        
        For any set of created scenarios, listing scenarios should return all scenarios 
        with their complete metadata.
        """
        async def run_test():
            # Create temporary manager
            temp_dir = Path(tempfile.mkdtemp())
            try:
                manager = ScenarioManager(scenarios_dir=temp_dir)
                created_scenarios = []
                
                # Create all scenarios
                for config in scenario_configs:
                    scenario = await manager.create_scenario(config)
                    created_scenarios.append(scenario)
                
                # List all scenarios
                listed_scenarios = await manager.list_scenarios()
                
                # Verify completeness - all created scenarios should be listed
                assert len(listed_scenarios) == len(created_scenarios)
                
                # Verify each created scenario is in the list
                created_ids = {s.id for s in created_scenarios}
                listed_ids = {s.id for s in listed_scenarios}
                assert created_ids == listed_ids
                
                # Verify metadata completeness for each scenario
                for listed_scenario in listed_scenarios:
                    # Find corresponding created scenario
                    created_scenario = next(s for s in created_scenarios if s.id == listed_scenario.id)
                    
                    # Verify all metadata is preserved
                    assert listed_scenario.name == created_scenario.name
                    assert listed_scenario.description == created_scenario.description
                    assert listed_scenario.type == created_scenario.type
                    assert listed_scenario.base_context == created_scenario.base_context
                    assert listed_scenario.critical_instructions == created_scenario.critical_instructions
                    assert listed_scenario.domain == created_scenario.domain
                    assert listed_scenario.created_at == created_scenario.created_at
                    assert listed_scenario.updated_at == created_scenario.updated_at
            finally:
                shutil.rmtree(temp_dir)
        
        # Run the async test
        asyncio.run(run_test())
    
    @given(scenario_config_dict_strategy(), scenario_update_dict_strategy())
    @settings(suppress_health_check=[HealthCheck.too_slow], max_examples=20)
    def test_scenario_update_persistence(self, scenario_config: dict, updates: dict):
        """
        **Feature: ai-context-failure-simulator, Property 4: Scenario Update Persistence**
        **Validates: Requirements 1.5**
        
        For any valid scenario and valid updates, modifying the scenario should result 
        in the changes being persisted and retrievable.
        """
        async def run_test():
            # Create temporary manager
            temp_dir = Path(tempfile.mkdtemp())
            try:
                manager = ScenarioManager(scenarios_dir=temp_dir)
                
                # Create initial scenario
                original_scenario = await manager.create_scenario(scenario_config)
                original_id = original_scenario.id
                
                # Update the scenario
                updated_scenario = await manager.update_scenario(original_id, updates)
                
                # Verify the update was applied
                for key, expected_value in updates.items():
                    actual_value = getattr(updated_scenario, key)
                    assert actual_value == expected_value, f"Update not applied for {key}: expected {expected_value}, got {actual_value}"
                
                # Verify the scenario can be retrieved with updates
                retrieved_scenario = await manager.load_scenario(original_id)
                
                # Verify persistence - all updates should be preserved
                for key, expected_value in updates.items():
                    actual_value = getattr(retrieved_scenario, key)
                    assert actual_value == expected_value, f"Update not persisted for {key}: expected {expected_value}, got {actual_value}"
                
                # Verify unchanged fields remain the same
                unchanged_fields = set(scenario_config.keys()) - set(updates.keys()) - {'updated_at'}
                for field in unchanged_fields:
                    if hasattr(retrieved_scenario, field):
                        original_value = getattr(original_scenario, field)
                        retrieved_value = getattr(retrieved_scenario, field)
                        assert retrieved_value == original_value, f"Unchanged field {field} was modified"
                
                # Verify updated_at timestamp was changed
                assert retrieved_scenario.updated_at > original_scenario.updated_at
            finally:
                shutil.rmtree(temp_dir)
        
        # Run the async test
        asyncio.run(run_test())
    
    @given(st.sampled_from([ScenarioType.SIGNAL_DROWNING, ScenarioType.CONFLICTING_INFORMATION, ScenarioType.PATTERN_POLLUTION]))
    @settings(suppress_health_check=[HealthCheck.too_slow], max_examples=30)
    def test_scenario_type_support(self, scenario_type: ScenarioType):
        """
        **Feature: ai-context-failure-simulator, Property 3: Scenario Type Support**
        **Validates: Requirements 1.4**
        
        For any of the three supported scenario types (signal_drowning, conflicting_information, 
        pattern_pollution), the system should successfully create and process scenarios of that type.
        """
        async def run_test():
            # Create temporary manager
            temp_dir = Path(tempfile.mkdtemp())
            try:
                manager = ScenarioManager(scenarios_dir=temp_dir)
                
                # Create type-appropriate configuration
                if scenario_type == ScenarioType.SIGNAL_DROWNING:
                    config = {
                        'name': f'Signal Drowning Test {scenario_type.value}',
                        'description': f'Test scenario for {scenario_type.value}',
                        'type': scenario_type.value,
                        'base_context': 'This is a substantial base context for embedding critical instructions within noise',
                        'critical_instructions': ['Follow this critical instruction carefully'],
                        'noise_config': {
                            'ratio': 0.7,  # Must be > 0 for signal drowning
                            'types': ['logs', 'documentation'],
                            'realism': 'medium'
                        },
                        'success_criteria': {
                            'target_accuracy': 0.8,
                            'required_instruction_following': True
                        },
                        'domain': 'test'
                    }
                elif scenario_type == ScenarioType.CONFLICTING_INFORMATION:
                    config = {
                        'name': f'Conflicting Info Test {scenario_type.value}',
                        'description': f'Test scenario for {scenario_type.value}',
                        'type': scenario_type.value,
                        'base_context': 'Base context with policies that will conflict with each other',
                        'critical_instructions': [
                            'Follow the first policy strictly',
                            'Always prioritize the second policy instead'
                        ],  # Must have at least 2 for conflicting info
                        'noise_config': {
                            'ratio': 0.3,
                            'types': ['documentation', 'conversations'],
                            'realism': 'high'
                        },
                        'success_criteria': {
                            'target_accuracy': 0.6,
                            'required_instruction_following': True
                        },
                        'domain': 'test'
                    }
                elif scenario_type == ScenarioType.PATTERN_POLLUTION:
                    config = {
                        'name': f'Pattern Pollution Test {scenario_type.value}',
                        'description': f'Test scenario for {scenario_type.value}',
                        'type': scenario_type.value,
                        'base_context': 'This is a substantial base context with multiple examples that demonstrate inappropriate patterns which should not be applied to the actual task at hand',  # Must be >= 50 chars
                        'critical_instructions': ['Follow the actual task instruction, not the examples'],
                        'noise_config': {
                            'ratio': 0.2,
                            'types': ['code', 'data'],
                            'realism': 'medium'
                        },
                        'success_criteria': {
                            'target_accuracy': 0.7,
                            'required_instruction_following': True
                        },
                        'domain': 'test'
                    }
                
                # Create the scenario - should succeed for all supported types
                scenario = await manager.create_scenario(config)
                
                # Verify the scenario was created with correct type
                assert scenario.type == scenario_type
                assert scenario.name == config['name']
                assert scenario.description == config['description']
                
                # Verify the scenario can be retrieved
                retrieved_scenario = await manager.load_scenario(scenario.id)
                assert retrieved_scenario.type == scenario_type
                assert retrieved_scenario.id == scenario.id
                
                # Verify the scenario appears in listings
                all_scenarios = await manager.list_scenarios()
                scenario_ids = [s.id for s in all_scenarios]
                assert scenario.id in scenario_ids
                
                # Verify type-specific validation was applied correctly
                if scenario_type == ScenarioType.SIGNAL_DROWNING:
                    assert len(scenario.critical_instructions) > 0
                    assert scenario.noise_config.ratio > 0
                    assert len(scenario.base_context.strip()) > 0
                elif scenario_type == ScenarioType.CONFLICTING_INFORMATION:
                    assert len(scenario.critical_instructions) >= 2
                    assert len(scenario.base_context.strip()) > 0
                elif scenario_type == ScenarioType.PATTERN_POLLUTION:
                    assert len(scenario.critical_instructions) > 0
                    assert len(scenario.base_context) >= 50
                    assert len(scenario.base_context.strip()) > 0
                
            finally:
                shutil.rmtree(temp_dir)
        
        # Run the async test
        asyncio.run(run_test())


class TestScenarioManagerUnitTests:
    """Unit tests for specific ScenarioManager edge cases."""
    
    @pytest.fixture
    def temp_scenario_manager(self):
        """Create a temporary scenario manager for testing."""
        temp_dir = Path(tempfile.mkdtemp())
        manager = ScenarioManager(scenarios_dir=temp_dir)
        yield manager
        shutil.rmtree(temp_dir)
    
    @pytest.mark.asyncio
    async def test_load_nonexistent_scenario(self, temp_scenario_manager):
        """Test loading a scenario that doesn't exist."""
        manager = temp_scenario_manager
        
        with pytest.raises(FileNotFoundError):
            await manager.load_scenario("nonexistent-id")
    
    @pytest.mark.asyncio
    async def test_update_nonexistent_scenario(self, temp_scenario_manager):
        """Test updating a scenario that doesn't exist."""
        manager = temp_scenario_manager
        
        with pytest.raises(FileNotFoundError):
            await manager.update_scenario("nonexistent-id", {"name": "Updated Name"})
    
    @pytest.mark.asyncio
    async def test_delete_scenario(self, temp_scenario_manager):
        """Test scenario deletion functionality."""
        manager = temp_scenario_manager
        
        # Create a scenario
        config = {
            'name': 'Test Scenario',
            'description': 'A test scenario',
            'type': 'signal_drowning',
            'base_context': 'Test context',
            'critical_instructions': ['Test instruction'],
            'noise_config': {
                'ratio': 0.5,
                'types': ['logs'],
                'realism': 'medium'
            },
            'success_criteria': {
                'target_accuracy': 0.8,
                'required_instruction_following': True
            },
            'domain': 'test'
        }
        
        scenario = await manager.create_scenario(config)
        scenario_id = scenario.id
        
        # Verify scenario exists
        loaded_scenario = await manager.load_scenario(scenario_id)
        assert loaded_scenario.id == scenario_id
        
        # Delete the scenario
        result = await manager.delete_scenario(scenario_id)
        assert result is True
        
        # Verify scenario no longer exists
        with pytest.raises(FileNotFoundError):
            await manager.load_scenario(scenario_id)
    
    @pytest.mark.asyncio
    async def test_empty_scenario_list(self, temp_scenario_manager):
        """Test listing scenarios when none exist."""
        manager = temp_scenario_manager
        
        scenarios = await manager.list_scenarios()
        assert scenarios == []

class TestScenarioTypeValidation:
    """Unit tests for scenario type-specific validation."""
    
    @pytest.fixture
    def temp_scenario_manager(self):
        """Create a temporary scenario manager for testing."""
        temp_dir = Path(tempfile.mkdtemp())
        manager = ScenarioManager(scenarios_dir=temp_dir)
        yield manager
        shutil.rmtree(temp_dir)
    
    @pytest.mark.asyncio
    async def test_signal_drowning_validation_success(self, temp_scenario_manager):
        """Test successful signal drowning scenario validation."""
        manager = temp_scenario_manager
        
        config = {
            'name': 'Signal Drowning Test',
            'description': 'Valid signal drowning scenario',
            'type': 'signal_drowning',
            'base_context': 'This is a substantial base context for embedding instructions',
            'critical_instructions': ['Follow this critical instruction'],
            'noise_config': {
                'ratio': 0.7,
                'types': ['logs'],
                'realism': 'medium'
            },
            'success_criteria': {
                'target_accuracy': 0.8,
                'required_instruction_following': True
            },
            'domain': 'test'
        }
        
        # Should not raise any exception
        scenario = await manager.create_scenario(config)
        assert scenario.type == ScenarioType.SIGNAL_DROWNING
    
    @pytest.mark.asyncio
    async def test_signal_drowning_validation_no_instructions(self, temp_scenario_manager):
        """Test signal drowning validation fails without critical instructions."""
        manager = temp_scenario_manager
        
        config = {
            'name': 'Invalid Signal Drowning',
            'description': 'Invalid signal drowning scenario',
            'type': 'signal_drowning',
            'base_context': 'Base context',
            'critical_instructions': [],  # Empty instructions
            'noise_config': {
                'ratio': 0.7,
                'types': ['logs'],
                'realism': 'medium'
            },
            'success_criteria': {
                'target_accuracy': 0.8,
                'required_instruction_following': True
            },
            'domain': 'test'
        }
        
        with pytest.raises(ValueError, match="Signal drowning scenarios must have critical instructions"):
            await manager.create_scenario(config)
    
    @pytest.mark.asyncio
    async def test_signal_drowning_validation_zero_noise(self, temp_scenario_manager):
        """Test signal drowning validation fails with zero noise ratio."""
        manager = temp_scenario_manager
        
        config = {
            'name': 'Invalid Signal Drowning',
            'description': 'Invalid signal drowning scenario',
            'type': 'signal_drowning',
            'base_context': 'Base context',
            'critical_instructions': ['Instruction'],
            'noise_config': {
                'ratio': 0.0,  # Zero noise ratio
                'types': ['logs'],
                'realism': 'medium'
            },
            'success_criteria': {
                'target_accuracy': 0.8,
                'required_instruction_following': True
            },
            'domain': 'test'
        }
        
        with pytest.raises(ValueError, match="Signal drowning scenarios must have noise ratio > 0"):
            await manager.create_scenario(config)
    
    @pytest.mark.asyncio
    async def test_conflicting_information_validation_success(self, temp_scenario_manager):
        """Test successful conflicting information scenario validation."""
        manager = temp_scenario_manager
        
        config = {
            'name': 'Conflicting Info Test',
            'description': 'Valid conflicting information scenario',
            'type': 'conflicting_information',
            'base_context': 'Base context with conflicting policies',
            'critical_instructions': ['First instruction', 'Conflicting second instruction'],
            'noise_config': {
                'ratio': 0.3,
                'types': ['documentation'],
                'realism': 'high'
            },
            'success_criteria': {
                'target_accuracy': 0.6,
                'required_instruction_following': True
            },
            'domain': 'test'
        }
        
        # Should not raise any exception
        scenario = await manager.create_scenario(config)
        assert scenario.type == ScenarioType.CONFLICTING_INFORMATION
    
    @pytest.mark.asyncio
    async def test_conflicting_information_validation_insufficient_instructions(self, temp_scenario_manager):
        """Test conflicting information validation fails with insufficient instructions."""
        manager = temp_scenario_manager
        
        config = {
            'name': 'Invalid Conflicting Info',
            'description': 'Invalid conflicting information scenario',
            'type': 'conflicting_information',
            'base_context': 'Base context',
            'critical_instructions': ['Only one instruction'],  # Need at least 2
            'noise_config': {
                'ratio': 0.3,
                'types': ['documentation'],
                'realism': 'high'
            },
            'success_criteria': {
                'target_accuracy': 0.6,
                'required_instruction_following': True
            },
            'domain': 'test'
        }
        
        with pytest.raises(ValueError, match="Conflicting information scenarios must have at least 2 critical instructions"):
            await manager.create_scenario(config)
    
    @pytest.mark.asyncio
    async def test_pattern_pollution_validation_success(self, temp_scenario_manager):
        """Test successful pattern pollution scenario validation."""
        manager = temp_scenario_manager
        
        config = {
            'name': 'Pattern Pollution Test',
            'description': 'Valid pattern pollution scenario',
            'type': 'pattern_pollution',
            'base_context': 'This is a substantial base context with examples that demonstrate inappropriate patterns for the task at hand',
            'critical_instructions': ['Follow the actual task instruction'],
            'noise_config': {
                'ratio': 0.2,
                'types': ['code'],
                'realism': 'medium'
            },
            'success_criteria': {
                'target_accuracy': 0.7,
                'required_instruction_following': True
            },
            'domain': 'test'
        }
        
        # Should not raise any exception
        scenario = await manager.create_scenario(config)
        assert scenario.type == ScenarioType.PATTERN_POLLUTION
    
    @pytest.mark.asyncio
    async def test_pattern_pollution_validation_insufficient_context(self, temp_scenario_manager):
        """Test pattern pollution validation fails with insufficient base context."""
        manager = temp_scenario_manager
        
        config = {
            'name': 'Invalid Pattern Pollution',
            'description': 'Invalid pattern pollution scenario',
            'type': 'pattern_pollution',
            'base_context': 'Short',  # Too short for patterns
            'critical_instructions': ['Task instruction'],
            'noise_config': {
                'ratio': 0.2,
                'types': ['code'],
                'realism': 'medium'
            },
            'success_criteria': {
                'target_accuracy': 0.7,
                'required_instruction_following': True
            },
            'domain': 'test'
        }
        
        with pytest.raises(ValueError, match="Pattern pollution scenarios must have substantial base context"):
            await manager.create_scenario(config)
    
    @pytest.mark.asyncio
    async def test_unsupported_scenario_type(self, temp_scenario_manager):
        """Test validation fails for unsupported scenario types."""
        manager = temp_scenario_manager
        
        # Test that pydantic validation catches invalid scenario types
        from pydantic import ValidationError
        from src.ai_context_simulator.core.models import ScenarioConfig, NoiseConfig, SuccessCriteria
        
        # This should fail at pydantic validation level
        with pytest.raises(ValidationError):
            ScenarioConfig(
                id="test-id",
                name="Invalid Type Test",
                description="Test with invalid type",
                type="invalid_type",  # This will be caught by pydantic
                base_context="Base context",
                critical_instructions=["Instruction"],
                noise_config=NoiseConfig(ratio=0.5, types=["logs"]),
                success_criteria=SuccessCriteria(target_accuracy=0.8),
                domain="test"
            )