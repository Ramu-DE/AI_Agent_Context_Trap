"""Property-based tests for SignalDrowningGenerator."""

import pytest
from hypothesis import given, strategies as st, assume, settings, HealthCheck
from src.ai_context_simulator.generators.signal_drowning import SignalDrowningGenerator
from src.ai_context_simulator.core.models import (
    ScenarioConfig, NoiseConfig, NoiseType, RealismLevel, 
    ScenarioType, SuccessCriteria
)


class TestSignalDrowningGenerator:
    """Test suite for SignalDrowningGenerator with property-based tests."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.generator = SignalDrowningGenerator()
    
    @given(
        noise_ratio=st.floats(min_value=0.0, max_value=0.9),
        base_context=st.text(alphabet=st.characters(whitelist_categories=('Lu', 'Ll', 'Nd', 'Pc', 'Pd', 'Zs')), min_size=10, max_size=50),
        instructions=st.lists(st.text(alphabet=st.characters(whitelist_categories=('Lu', 'Ll', 'Nd', 'Pc', 'Pd', 'Zs')), min_size=5, max_size=30), min_size=1, max_size=3),
        domain=st.text(alphabet=st.characters(whitelist_categories=('Lu', 'Ll')), min_size=3, max_size=10)
    )
    @settings(suppress_health_check=[HealthCheck.too_slow, HealthCheck.filter_too_much], max_examples=50)
    def test_signal_preservation_in_noise(self, noise_ratio, base_context, instructions, domain):
        """
        Feature: ai-context-failure-simulator, Property 5: Signal Preservation in Noise
        
        For any signal drowning scenario with varying noise ratios, 
        the critical instructions should remain unchanged while noise content increases proportionally.
        **Validates: Requirements 2.1, 2.2**
        """
        # Ensure we have valid text content
        assume(len(base_context.strip()) > 0)
        assume(all(len(inst.strip()) > 0 for inst in instructions))
        assume(len(domain.strip()) > 0)
        
        # Create scenario configuration
        noise_config = NoiseConfig(
            ratio=noise_ratio,
            types=[NoiseType.LOGS, NoiseType.DOCUMENTATION],
            realism=RealismLevel.MEDIUM
        )
        
        scenario = ScenarioConfig(
            id="test_scenario",
            name="Test Signal Drowning",
            description="Test scenario for signal preservation",
            type=ScenarioType.SIGNAL_DROWNING,
            base_context=base_context,
            critical_instructions=instructions,
            noise_config=noise_config,
            success_criteria=SuccessCriteria(target_accuracy=0.8),
            domain=domain
        )
        
        # Generate context
        generated_context, context_stats = self.generator.generate_context(scenario)
        
        # Verify signal preservation: all critical instructions should be present
        for instruction in instructions:
            assert instruction in generated_context, f"Critical instruction '{instruction}' not found in generated context"
        
        # Verify base context is preserved
        assert base_context in generated_context, "Base context not found in generated context"
        
        # Verify noise ratio is approximately correct (allowing for some variance due to discrete word boundaries)
        if noise_ratio > 0:
            actual_noise_ratio = context_stats.noise_tokens / context_stats.total_tokens
            # Allow 20% variance due to discrete word boundaries and rounding
            expected_min = max(0, noise_ratio - 0.2)
            expected_max = min(1.0, noise_ratio + 0.2)
            assert expected_min <= actual_noise_ratio <= expected_max, \
                f"Noise ratio {actual_noise_ratio} not within expected range [{expected_min}, {expected_max}]"
    
    @given(
        base_context=st.text(alphabet=st.characters(whitelist_categories=('Lu', 'Ll', 'Nd', 'Pc', 'Pd', 'Zs')), min_size=10, max_size=50),
        instructions=st.lists(st.text(alphabet=st.characters(whitelist_categories=('Lu', 'Ll', 'Nd', 'Pc', 'Pd', 'Zs')), min_size=5, max_size=30), min_size=1, max_size=3),
        noise_ratio=st.floats(min_value=0.1, max_value=0.8)
    )
    @settings(suppress_health_check=[HealthCheck.too_slow, HealthCheck.filter_too_much], max_examples=50)
    def test_instruction_position_tracking(self, base_context, instructions, noise_ratio):
        """
        Feature: ai-context-failure-simulator, Property 6: Instruction Position Tracking
        
        For any generated context with embedded instructions, 
        the system should correctly track and report the positions of all critical instructions.
        **Validates: Requirements 2.1, 2.2, 2.3**
        """
        # Ensure we have valid text content
        assume(len(base_context.strip()) > 0)
        assume(all(len(inst.strip()) > 0 for inst in instructions))
        
        # Create scenario configuration
        noise_config = NoiseConfig(
            ratio=noise_ratio,
            types=[NoiseType.LOGS],
            realism=RealismLevel.LOW
        )
        
        scenario = ScenarioConfig(
            id="test_position_tracking",
            name="Test Position Tracking",
            description="Test scenario for position tracking",
            type=ScenarioType.SIGNAL_DROWNING,
            base_context=base_context,
            critical_instructions=instructions,
            noise_config=noise_config,
            success_criteria=SuccessCriteria(target_accuracy=0.8),
            domain="test"
        )
        
        # Generate context
        generated_context, context_stats = self.generator.generate_context(scenario)
        
        # Verify position tracking
        assert len(context_stats.instruction_positions) == len(instructions), \
            f"Expected {len(instructions)} position entries, got {len(context_stats.instruction_positions)}"
        
        # Verify all positions are valid (non-negative integers)
        for position in context_stats.instruction_positions:
            assert isinstance(position, int), f"Position {position} is not an integer"
            assert position >= 0, f"Position {position} is negative"
        
        # Verify positions are reasonable (not beyond the context length)
        context_parts = generated_context.split()
        max_reasonable_position = len(context_parts)
        for position in context_stats.instruction_positions:
            assert position <= max_reasonable_position, \
                f"Position {position} exceeds reasonable bounds ({max_reasonable_position})"