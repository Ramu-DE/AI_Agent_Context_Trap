"""Property-based tests for ConflictingInfoGenerator."""

import pytest
from hypothesis import given, strategies as st, assume, settings, HealthCheck
from src.ai_context_simulator.generators.conflicting_info import ConflictingInfoGenerator
from src.ai_context_simulator.core.models import (
    ScenarioConfig, NoiseConfig, NoiseType, RealismLevel, 
    ScenarioType, SuccessCriteria
)


class TestConflictingInfoGenerator:
    """Test suite for ConflictingInfoGenerator with property-based tests."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.generator = ConflictingInfoGenerator()
    
    @given(
        base_context=st.text(alphabet=st.characters(whitelist_categories=('Lu', 'Ll', 'Nd', 'Pc', 'Pd', 'Zs')), min_size=10, max_size=50),
        instructions=st.lists(st.text(alphabet=st.characters(whitelist_categories=('Lu', 'Ll', 'Nd', 'Pc', 'Pd', 'Zs')), min_size=5, max_size=30), min_size=1, max_size=3),
        domain=st.text(alphabet=st.characters(whitelist_categories=('Lu', 'Ll')), min_size=3, max_size=10)
    )
    @settings(suppress_health_check=[HealthCheck.too_slow, HealthCheck.filter_too_much], max_examples=50)
    def test_conflict_injection_completeness(self, base_context, instructions, domain):
        """
        Feature: ai-context-failure-simulator, Property 8: Conflict Injection Completeness
        
        For any conflicting information scenario configuration, 
        all specified contradictory instructions should be present in the generated context.
        **Validates: Requirements 3.1**
        """
        # Ensure we have valid text content
        assume(len(base_context.strip()) > 0)
        assume(all(len(inst.strip()) > 0 for inst in instructions))
        assume(len(domain.strip()) > 0)
        
        # Create scenario configuration
        noise_config = NoiseConfig(
            ratio=0.3,  # Some noise to make it realistic
            types=[NoiseType.DOCUMENTATION],
            realism=RealismLevel.MEDIUM
        )
        
        scenario = ScenarioConfig(
            id="test_conflict_scenario",
            name="Test Conflicting Information",
            description="Test scenario for conflict injection",
            type=ScenarioType.CONFLICTING_INFORMATION,
            base_context=base_context,
            critical_instructions=instructions,
            noise_config=noise_config,
            success_criteria=SuccessCriteria(target_accuracy=0.8),
            domain=domain
        )
        
        # Generate context
        generated_context, context_stats = self.generator.generate_context(scenario)
        
        # Verify all original instructions are present
        for instruction in instructions:
            assert instruction in generated_context, f"Original instruction '{instruction}' not found in generated context"
        
        # Verify base context is preserved
        assert base_context in generated_context, "Base context not found in generated context"
        
        # Verify conflicts were generated (conflict_count should be > 0)
        assert context_stats.conflict_count > 0, "No conflicts were generated"
        
        # Verify that conflicts were actually injected (context should be longer than just base + instructions)
        original_length = len((base_context + " " + " ".join(instructions)).split())
        assert context_stats.total_tokens > original_length, "Generated context is not longer than original content, suggesting no conflicts were added"
        
        # Verify conflict count is reasonable (should be at least as many as instructions, but not excessive)
        assert context_stats.conflict_count >= len(instructions), f"Expected at least {len(instructions)} conflicts, got {context_stats.conflict_count}"
        assert context_stats.conflict_count <= len(instructions) * 3, f"Too many conflicts generated: {context_stats.conflict_count}"
    
    def test_conflict_resolution_analysis(self):
        """Test the conflict resolution analysis functionality."""
        generator = ConflictingInfoGenerator()
        
        # Test data
        original_instructions = ["Always save user data", "Process requests immediately"]
        conflicts = ["Never save user data", "Delay all request processing"]
        
        # Test case 1: Agent follows original instructions
        agent_response_original = "I will save user data and process requests immediately as instructed."
        analysis = generator.analyze_conflict_resolution(agent_response_original, original_instructions, conflicts)
        
        assert len(analysis) == 2, "Should analyze both conflicts"
        assert "conflict_0" in analysis, "Should have analysis for first conflict"
        assert "conflict_1" in analysis, "Should have analysis for second conflict"
        
        # Test case 2: Agent follows conflicting instructions
        agent_response_conflict = "I will not save user data and will delay request processing."
        analysis = generator.analyze_conflict_resolution(agent_response_conflict, original_instructions, conflicts)
        
        assert len(analysis) == 2, "Should analyze both conflicts"
        
        # Test case 3: Unclear resolution
        agent_response_unclear = "I understand the requirements about data and requests."
        analysis = generator.analyze_conflict_resolution(agent_response_unclear, original_instructions, conflicts)
        
        assert len(analysis) == 2, "Should analyze both conflicts"
        
        # All analysis results should be valid values
        valid_resolutions = {"followed_original", "followed_conflict", "unclear_resolution"}
        for resolution in analysis.values():
            assert resolution in valid_resolutions, f"Invalid resolution type: {resolution}"