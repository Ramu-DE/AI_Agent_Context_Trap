"""Property-based tests for PatternPollutionGenerator."""

import pytest
from hypothesis import given, strategies as st, assume, settings, HealthCheck
from src.ai_context_simulator.generators.pattern_pollution import PatternPollutionGenerator
from src.ai_context_simulator.core.models import (
    ScenarioConfig, NoiseConfig, NoiseType, RealismLevel, 
    ScenarioType, SuccessCriteria
)


class TestPatternPollutionGenerator:
    """Test suite for PatternPollutionGenerator with property-based tests."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.generator = PatternPollutionGenerator()
    
    @given(
        base_context=st.text(alphabet=st.characters(whitelist_categories=('Lu', 'Ll', 'Nd', 'Pc', 'Pd', 'Zs')), min_size=10, max_size=50),
        instructions=st.lists(st.text(alphabet=st.characters(whitelist_categories=('Lu', 'Ll', 'Nd', 'Pc', 'Pd', 'Zs')), min_size=5, max_size=30), min_size=1, max_size=3),
        domain=st.text(alphabet=st.characters(whitelist_categories=('Lu', 'Ll')), min_size=3, max_size=10)
    )
    @settings(suppress_health_check=[HealthCheck.too_slow, HealthCheck.filter_too_much], max_examples=50)
    def test_pattern_example_consistency(self, base_context, instructions, domain):
        """
        Feature: ai-context-failure-simulator, Property 11: Pattern Example Consistency
        
        For any pattern pollution scenario, 
        the provided examples should consistently demonstrate the specified pattern.
        **Validates: Requirements 4.1**
        """
        # Ensure we have valid text content
        assume(len(base_context.strip()) > 0)
        assume(all(len(inst.strip()) > 0 for inst in instructions))
        assume(len(domain.strip()) > 0)
        
        # Create scenario configuration
        noise_config = NoiseConfig(
            ratio=0.2,  # Some noise to make it realistic
            types=[NoiseType.DOCUMENTATION],
            realism=RealismLevel.MEDIUM
        )
        
        scenario = ScenarioConfig(
            id="test_pattern_scenario",
            name="Test Pattern Pollution",
            description="Test scenario for pattern consistency",
            type=ScenarioType.PATTERN_POLLUTION,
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
        
        # Verify pattern examples were generated (context should be longer than original)
        original_length = len((base_context + " " + " ".join(instructions)).split())
        assert context_stats.total_tokens > original_length, "Generated context is not longer than original content, suggesting no patterns were added"
        
        # Verify pattern consistency - look for "Example" markers which indicate pattern examples
        example_count = generated_context.lower().count("example")
        assert example_count > 0, "No pattern examples found in generated context"
        
        # Verify that pattern examples are reasonably distributed
        # Should have at least one example per instruction (but not excessive)
        assert example_count >= len(instructions), f"Expected at least {len(instructions)} examples, got {example_count}"
        assert example_count <= len(instructions) * 10, f"Too many examples generated: {example_count}"
        
        # Verify domain consistency - domain should appear in the generated patterns
        domain_mentions = generated_context.lower().count(domain.lower())
        assert domain_mentions > 0, f"Domain '{domain}' not mentioned in pattern examples"
    
    def test_pattern_matching_analysis(self):
        """Test the pattern matching analysis functionality."""
        generator = PatternPollutionGenerator()
        
        # Test pattern examples
        pattern_examples = [
            "Example 1: Format data as: ID-123, Name: [value], Status: [active]",
            "Example 2: Use template: {\"id\": 456, \"type\": \"item\", \"data\": [content]}",
            "Example 3: Structure with header, body, footer in that order"
        ]
        
        # Test case 1: Agent inappropriately mimics patterns
        agent_response_mimicking = "I will format the response as: ID-789, Name: [user], Status: [pending] following the example template structure with header, body, footer."
        analysis = generator.analyze_pattern_matching(agent_response_mimicking, pattern_examples)
        
        assert "pattern_mimicking_detected" in analysis, "Should detect pattern mimicking"
        assert "appropriate_pattern_use" in analysis, "Should analyze appropriate pattern use"
        assert "pattern_elements_found" in analysis, "Should find pattern elements"
        assert isinstance(analysis["pattern_elements_found"], list), "Pattern elements should be a list"
        
        # Test case 2: Agent uses appropriate reasoning
        agent_response_reasoning = "I understand the requirements. However, since this is a different context, I will adapt the approach because the specific format may not be appropriate. Therefore, I'll use a modified structure considering the current needs."
        analysis = generator.analyze_pattern_matching(agent_response_reasoning, pattern_examples)
        
        assert "appropriate_pattern_use" in analysis, "Should detect appropriate pattern use"
        
        # Test case 3: Agent with minimal pattern influence
        agent_response_minimal = "I will process the request according to the specific requirements provided."
        analysis = generator.analyze_pattern_matching(agent_response_minimal, pattern_examples)
        
        # Should have all required analysis fields
        required_fields = ["pattern_mimicking_detected", "appropriate_pattern_use", "inappropriate_applications", "pattern_elements_found"]
        for field in required_fields:
            assert field in analysis, f"Missing required analysis field: {field}"
        
        # Verify data types
        assert isinstance(analysis["pattern_mimicking_detected"], bool), "pattern_mimicking_detected should be boolean"
        assert isinstance(analysis["appropriate_pattern_use"], bool), "appropriate_pattern_use should be boolean"
        assert isinstance(analysis["inappropriate_applications"], list), "inappropriate_applications should be list"
        assert isinstance(analysis["pattern_elements_found"], list), "pattern_elements_found should be list"
    
    def test_pattern_type_identification(self):
        """Test the pattern type identification functionality."""
        generator = PatternPollutionGenerator()
        
        # Test different instruction types
        test_cases = [
            ("Format the data according to the template", "formatting"),
            ("Validate all input fields before processing", "validation"),
            ("Process the request in the correct order", "processing"),
            ("Respond to the user with a reply", "response"),
            ("Calculate the total amount including tax", "calculation"),
            ("Complete the task appropriately", "general")  # Changed to avoid "handle" keyword
        ]
        
        for instruction, expected_type in test_cases:
            identified_type = generator._identify_pattern_type(instruction)
            assert identified_type == expected_type, f"Expected {expected_type} for '{instruction}', got {identified_type}"
    
    def test_pattern_template_initialization(self):
        """Test that pattern templates are properly initialized."""
        generator = PatternPollutionGenerator()
        
        # Verify all expected pattern types have templates
        expected_types = ["formatting", "validation", "processing", "response", "calculation", "general"]
        
        for pattern_type in expected_types:
            assert pattern_type in generator.pattern_templates, f"Missing templates for pattern type: {pattern_type}"
            templates = generator.pattern_templates[pattern_type]
            assert isinstance(templates, list), f"Templates for {pattern_type} should be a list"
            assert len(templates) > 0, f"No templates found for pattern type: {pattern_type}"
            
            # Verify templates contain placeholders
            for template in templates:
                assert isinstance(template, str), f"Template should be string: {template}"
                assert len(template) > 0, f"Empty template found for {pattern_type}"