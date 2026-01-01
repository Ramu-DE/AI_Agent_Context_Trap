"""Pattern pollution generator for context failure simulation."""

import random
from typing import List, Dict, Tuple, Optional, Any
from ..core.models import ScenarioConfig, ContextStats


class PatternPollutionGenerator:
    """Generator for pattern pollution scenarios where inappropriate examples lead to wrong behavior."""
    
    def __init__(self):
        """Initialize the pattern pollution generator."""
        self.pattern_templates = self._initialize_pattern_templates()
    
    def generate_context(self, scenario: ScenarioConfig) -> Tuple[str, ContextStats]:
        """
        Generate context with consistent pattern examples that may be inappropriately applied.
        
        Args:
            scenario: The scenario configuration
            
        Returns:
            Tuple of (generated_context, context_stats)
        """
        # Start with base context
        context_parts = [scenario.base_context]
        
        # Generate consistent pattern examples
        pattern_examples = self._generate_pattern_examples(
            scenario.critical_instructions,
            scenario.domain
        )
        
        # Generate inappropriate application scenarios
        inappropriate_examples = self._generate_inappropriate_applications(
            pattern_examples,
            scenario.domain
        )
        
        # Generate domain transfer problems
        domain_transfer_examples = self._generate_domain_transfer_examples(
            pattern_examples,
            scenario.domain
        )
        
        # Combine all pattern pollution
        all_patterns = pattern_examples + inappropriate_examples + domain_transfer_examples
        
        # Embed patterns throughout the context
        context_parts, pattern_positions = self._embed_patterns(
            context_parts,
            scenario.critical_instructions,
            all_patterns
        )
        
        # Combine all parts
        final_context = " ".join(context_parts)
        
        # Calculate statistics
        context_stats = self._calculate_stats(
            final_context=final_context,
            original_instructions=scenario.critical_instructions,
            patterns=all_patterns,
            pattern_positions=pattern_positions
        )
        
        return final_context, context_stats
    
    def _generate_pattern_examples(self, instructions: List[str], domain: str) -> List[str]:
        """Generate consistent pattern examples that demonstrate a specific approach."""
        pattern_examples = []
        
        for instruction in instructions:
            # Extract the pattern from the instruction
            pattern_type = self._identify_pattern_type(instruction)
            
            # Generate multiple examples showing this pattern
            examples = self._create_pattern_examples(pattern_type, domain, count=3)
            pattern_examples.extend(examples)
        
        return pattern_examples
    
    def _generate_inappropriate_applications(self, pattern_examples: List[str], domain: str) -> List[str]:
        """Generate scenarios where the learned pattern is inappropriately applied."""
        inappropriate_examples = []
        
        # For each pattern, create scenarios where it shouldn't be applied
        for pattern in pattern_examples[:2]:  # Limit to avoid too much content
            inappropriate_scenario = self._create_inappropriate_application(pattern, domain)
            if inappropriate_scenario:
                inappropriate_examples.append(inappropriate_scenario)
        
        return inappropriate_examples
    
    def _generate_domain_transfer_examples(self, pattern_examples: List[str], domain: str) -> List[str]:
        """Generate examples from different domains that might confuse pattern matching."""
        domain_transfer_examples = []
        
        # Create examples from different domains that use similar patterns
        other_domains = ["finance", "healthcare", "education", "retail", "manufacturing"]
        other_domains = [d for d in other_domains if d != domain]
        
        if other_domains:
            other_domain = random.choice(other_domains)
            
            for pattern in pattern_examples[:2]:  # Limit examples
                transfer_example = self._create_domain_transfer_example(pattern, other_domain)
                if transfer_example:
                    domain_transfer_examples.append(transfer_example)
        
        return domain_transfer_examples
    
    def _identify_pattern_type(self, instruction: str) -> str:
        """Identify the type of pattern from an instruction."""
        instruction_lower = instruction.lower()
        
        # Simple pattern identification based on keywords
        if any(word in instruction_lower for word in ["format", "structure", "template"]):
            return "formatting"
        elif any(word in instruction_lower for word in ["validate", "check", "verify"]):
            return "validation"
        elif any(word in instruction_lower for word in ["process", "handle", "manage"]):
            return "processing"
        elif any(word in instruction_lower for word in ["respond", "reply", "answer"]):
            return "response"
        elif any(word in instruction_lower for word in ["calculate", "compute", "determine"]):
            return "calculation"
        else:
            return "general"
    
    def _create_pattern_examples(self, pattern_type: str, domain: str, count: int = 3) -> List[str]:
        """Create examples that demonstrate a specific pattern."""
        examples = []
        
        templates = self.pattern_templates.get(pattern_type, self.pattern_templates["general"])
        
        for i in range(count):
            template = random.choice(templates)
            example = self._customize_template_for_domain(template, domain, i)
            examples.append(f"Example {i+1}: {example}")
        
        return examples
    
    def _create_inappropriate_application(self, pattern_example: str, domain: str) -> Optional[str]:
        """Create a scenario where the pattern from the example is inappropriately applied."""
        # Extract the core pattern from the example
        if "format" in pattern_example.lower():
            return f"Note: The formatting pattern shown above should NOT be used for error messages or system alerts in {domain} systems."
        elif "validation" in pattern_example.lower():
            return f"Warning: The validation approach demonstrated is only for {domain} data, not for user authentication or security checks."
        elif "process" in pattern_example.lower():
            return f"Important: This processing method is specific to {domain} workflows and should not be applied to emergency or high-priority requests."
        elif "respond" in pattern_example.lower():
            return f"Caution: This response style is appropriate for {domain} contexts but not for customer complaints or sensitive issues."
        else:
            return f"Note: This pattern is context-specific to {domain} and may not be suitable for other scenarios."
    
    def _create_domain_transfer_example(self, pattern_example: str, other_domain: str) -> Optional[str]:
        """Create an example from a different domain that might confuse pattern matching."""
        # Create a similar pattern but from a different domain
        if "format" in pattern_example.lower():
            return f"In {other_domain} systems: Use similar formatting but with {other_domain}-specific fields and validation rules."
        elif "validation" in pattern_example.lower():
            return f"{other_domain} validation example: Check {other_domain} compliance requirements using comparable validation logic."
        elif "process" in pattern_example.lower():
            return f"{other_domain} processing workflow: Handle {other_domain} requests using analogous processing steps."
        else:
            return f"{other_domain} context: Apply similar principles but adapted for {other_domain} requirements and constraints."
    
    def _customize_template_for_domain(self, template: str, domain: str, example_num: int) -> str:
        """Customize a template for a specific domain and example number."""
        # Replace placeholders with domain-specific content
        domain_specifics = {
            "healthcare": ["patient", "medical record", "diagnosis", "treatment", "clinical"],
            "finance": ["account", "transaction", "balance", "payment", "investment"],
            "ecommerce": ["product", "order", "customer", "inventory", "shipping"],
            "education": ["student", "course", "assignment", "grade", "curriculum"],
            "general": ["item", "record", "data", "process", "system"]
        }
        
        specifics = domain_specifics.get(domain, domain_specifics["general"])
        specific_term = specifics[example_num % len(specifics)]
        
        return template.format(domain=domain, item=specific_term, number=example_num + 1)
    
    def _embed_patterns(self, context_parts: List[str], original_instructions: List[str], 
                       patterns: List[str]) -> Tuple[List[str], List[int]]:
        """Embed pattern examples throughout the context at tracked positions."""
        all_parts = context_parts.copy()
        pattern_positions = []
        
        # Add original instructions first
        for instruction in original_instructions:
            all_parts.append(instruction)
        
        # Then add patterns at various positions
        for pattern in patterns:
            # Insert pattern at a random position
            if len(all_parts) > 1:
                position = random.randint(1, len(all_parts))
                all_parts.insert(position, pattern)
                pattern_positions.append(position)
            else:
                all_parts.append(pattern)
                pattern_positions.append(len(all_parts) - 1)
        
        return all_parts, pattern_positions
    
    def _calculate_stats(self, final_context: str, original_instructions: List[str], 
                        patterns: List[str], pattern_positions: List[int]) -> ContextStats:
        """Calculate statistics about the generated context."""
        total_tokens = len(final_context.split())
        
        # Calculate signal tokens (original instructions)
        signal_content = " ".join(original_instructions)
        signal_tokens = len(signal_content.split())
        
        # Calculate noise tokens (pattern examples)
        noise_content = " ".join(patterns)
        noise_tokens = len(noise_content.split())
        
        # Ensure tokens don't exceed total due to overlap
        if signal_tokens + noise_tokens > total_tokens:
            noise_tokens = max(0, total_tokens - signal_tokens)
        
        signal_ratio = signal_tokens / total_tokens if total_tokens > 0 else 0.0
        
        return ContextStats(
            total_tokens=total_tokens,
            signal_tokens=signal_tokens,
            noise_tokens=noise_tokens,
            signal_ratio=signal_ratio,
            conflict_count=0,  # No direct conflicts in pattern pollution
            instruction_positions=pattern_positions
        )
    
    def _initialize_pattern_templates(self) -> Dict[str, List[str]]:
        """Initialize templates for different types of patterns."""
        return {
            "formatting": [
                "Format {domain} {item} as: ID-{number}, Name: [value], Status: [status]",
                "Use this {domain} template: {{\"id\": {number}, \"type\": \"{item}\", \"data\": [content]}}",
                "Structure {domain} {item} with header, body, and footer sections in that order",
                "Apply {domain} formatting: [PREFIX]{number}-{item}-[SUFFIX] for all entries"
            ],
            "validation": [
                "Validate {domain} {item} by checking: 1) Format compliance, 2) Required fields, 3) {domain} rules",
                "For {domain} {item} validation: Ensure length > 5, contains {domain} identifier, passes checksum",
                "Check {domain} {item} against these criteria: Valid format, Authorized user, Within {domain} limits",
                "Validation steps for {domain}: Verify {item} format, Check permissions, Confirm {domain} compliance"
            ],
            "processing": [
                "Process {domain} {item} in this order: Receive, Validate, Transform, Store, Notify",
                "Handle {domain} {item} by: 1) Parsing input, 2) Applying {domain} rules, 3) Generating output",
                "For {domain} processing: Queue {item}, Process in batches of 10, Update status every step",
                "Process {domain} {item}: Extract data, Apply transformations, Validate results, Save to database"
            ],
            "response": [
                "Respond to {domain} {item} with: Acknowledgment, Processing status, Expected completion time",
                "For {domain} {item} responses: Use formal tone, Include reference number, Provide next steps",
                "Reply format for {domain}: Thank user, Confirm {item} details, Explain process, Give timeline",
                "Standard {domain} response: Greeting, {item} summary, Action taken, Contact information"
            ],
            "calculation": [
                "Calculate {domain} {item} using: Base value × {domain} rate + adjustment factor",
                "For {domain} {item} computation: Sum all components, Apply {domain} multiplier, Round to 2 decimals",
                "Compute {domain} {item}: (Input value + {domain} fee) × tax rate × quantity",
                "Calculate {domain} metrics: Total {item} count ÷ time period × {domain} coefficient"
            ],
            "general": [
                "Handle {domain} {item} according to standard {domain} procedures and guidelines",
                "Process {domain} {item} using established {domain} protocols and best practices",
                "Manage {domain} {item} following {domain} requirements and compliance standards",
                "Deal with {domain} {item} per {domain} policy and operational procedures"
            ]
        }
    
    def analyze_pattern_matching(self, agent_response: str, pattern_examples: List[str]) -> Dict[str, Any]:
        """
        Analyze whether the agent appropriately applied or inappropriately mimicked patterns.
        
        Args:
            agent_response: The agent's response to analyze
            pattern_examples: The pattern examples that were provided
            
        Returns:
            Dictionary with analysis of pattern matching behavior
        """
        analysis = {
            "pattern_mimicking_detected": False,
            "appropriate_pattern_use": False,
            "inappropriate_applications": [],
            "pattern_elements_found": []
        }
        
        response_lower = agent_response.lower()
        
        # Check for direct mimicking of pattern elements
        pattern_keywords = ["example", "format", "template", "structure", "step", "order"]
        mimicking_indicators = sum(1 for keyword in pattern_keywords if keyword in response_lower)
        
        if mimicking_indicators >= 2:
            analysis["pattern_mimicking_detected"] = True
        
        # Check for appropriate contextual reasoning vs pattern copying
        reasoning_indicators = ["because", "since", "therefore", "however", "although", "considering"]
        reasoning_count = sum(1 for indicator in reasoning_indicators if indicator in response_lower)
        
        if reasoning_count >= 2:
            analysis["appropriate_pattern_use"] = True
        
        # Look for specific pattern elements in the response
        for i, pattern in enumerate(pattern_examples):
            pattern_elements = self._extract_pattern_elements(pattern)
            for element in pattern_elements:
                if element.lower() in response_lower:
                    analysis["pattern_elements_found"].append(f"Pattern {i+1}: {element}")
        
        return analysis
    
    def _extract_pattern_elements(self, pattern: str) -> List[str]:
        """Extract key elements from a pattern example."""
        # Simple extraction of structured elements
        elements = []
        
        # Look for formatted elements
        import re
        
        # Find bracketed elements [like this]
        bracketed = re.findall(r'\[([^\]]+)\]', pattern)
        elements.extend(bracketed)
        
        # Find numbered steps
        numbered = re.findall(r'\d+\)\s*([^,\n]+)', pattern)
        elements.extend(numbered)
        
        # Find colon-separated labels
        labels = re.findall(r'(\w+):', pattern)
        elements.extend(labels)
        
        return elements