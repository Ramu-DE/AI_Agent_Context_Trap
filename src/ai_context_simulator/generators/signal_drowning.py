"""Signal drowning generator for context failure simulation."""

import random
from typing import List, Dict, Tuple, Optional
from ..core.models import ScenarioConfig, NoiseConfig, NoiseType, RealismLevel, ContextStats


class SignalDrowningGenerator:
    """Generator for signal drowning scenarios where critical instructions get lost in noise."""
    
    def __init__(self):
        """Initialize the signal drowning generator."""
        self.noise_templates = self._initialize_noise_templates()
    
    def generate_context(self, scenario: ScenarioConfig) -> Tuple[str, ContextStats]:
        """
        Generate context with critical instructions embedded in noise.
        
        Args:
            scenario: The scenario configuration
            
        Returns:
            Tuple of (generated_context, context_stats)
        """
        noise_config = scenario.noise_config
        
        # Calculate target lengths based on noise ratio
        base_length = len(scenario.base_context.split())
        instruction_length = sum(len(inst.split()) for inst in scenario.critical_instructions)
        signal_length = base_length + instruction_length
        
        if noise_config.ratio > 0:
            # Calculate total target length to achieve desired noise ratio
            # If we want noise_ratio = noise / total, then:
            # total = signal / (1 - noise_ratio)
            # noise = total - signal
            target_total_length = signal_length / (1 - noise_config.ratio)
            target_noise_length = max(0, round(target_total_length - signal_length))
        else:
            target_noise_length = 0
        
        # Generate noise content
        noise_content = self._generate_noise(
            target_length=target_noise_length,
            noise_types=noise_config.types,
            realism=noise_config.realism,
            domain=scenario.domain
        )
        
        # Embed critical instructions at various positions
        context_parts, instruction_positions = self._embed_instructions(
            base_context=scenario.base_context,
            instructions=scenario.critical_instructions,
            noise_content=noise_content
        )
        
        # Combine all parts
        final_context = " ".join(context_parts)
        
        # Calculate statistics
        context_stats = self._calculate_stats(
            final_context=final_context,
            signal_content=scenario.base_context + " " + " ".join(scenario.critical_instructions),
            noise_content=" ".join(noise_content),
            instruction_positions=instruction_positions
        )
        
        return final_context, context_stats
    
    def _generate_noise(self, target_length: int, noise_types: List[NoiseType], 
                       realism: RealismLevel, domain: str) -> List[str]:
        """Generate noise content of specified length and types."""
        if target_length <= 0:
            return []
        
        noise_content = []
        current_length = 0
        
        # If no noise types specified, use all types
        if not noise_types:
            noise_types = list(NoiseType)
        
        while current_length < target_length:
            # Randomly select a noise type
            noise_type = random.choice(noise_types)
            
            # Generate content for this type, but limit it to remaining length
            remaining_length = target_length - current_length
            content = self._generate_noise_by_type(noise_type, realism, domain, max_length=remaining_length)
            
            # Truncate if necessary to meet target length
            content_words = content.split()
            if len(content_words) > remaining_length:
                content_words = content_words[:remaining_length]
                content = " ".join(content_words)
            
            if content.strip():  # Only add non-empty content
                noise_content.append(content)
                current_length += len(content.split())
        
        return noise_content
    
    def _generate_noise_by_type(self, noise_type: NoiseType, realism: RealismLevel, domain: str, max_length: int = None) -> str:
        """Generate specific type of noise content."""
        templates = self.noise_templates.get(noise_type, [])
        
        if not templates:
            # Fallback generic noise
            return self._generate_generic_noise(realism, domain, max_length)
        
        template = random.choice(templates)
        
        # Customize template based on realism level and domain
        if realism == RealismLevel.HIGH:
            content = self._customize_template_high_realism(template, domain)
        elif realism == RealismLevel.MEDIUM:
            content = self._customize_template_medium_realism(template, domain)
        else:
            content = self._customize_template_low_realism(template, domain)
        
        # Truncate if max_length is specified
        if max_length is not None:
            words = content.split()
            if len(words) > max_length:
                words = words[:max_length]
                content = " ".join(words)
        
        return content
    
    def _embed_instructions(self, base_context: str, instructions: List[str], 
                          noise_content: List[str]) -> Tuple[List[str], List[int]]:
        """Embed critical instructions within noise content at tracked positions."""
        all_parts = [base_context] + noise_content
        instruction_positions = []
        
        # Insert instructions at various positions
        for i, instruction in enumerate(instructions):
            if len(all_parts) > 1:
                # Insert at random position (not at the very beginning)
                position = random.randint(1, len(all_parts))
                all_parts.insert(position, instruction)
                instruction_positions.append(position)
            else:
                # If only base context, append instruction
                all_parts.append(instruction)
                instruction_positions.append(len(all_parts) - 1)
        
        return all_parts, instruction_positions
    
    def _calculate_stats(self, final_context: str, signal_content: str, 
                        noise_content: str, instruction_positions: List[int]) -> ContextStats:
        """Calculate statistics about the generated context."""
        total_tokens = len(final_context.split())
        signal_tokens = len(signal_content.split())
        noise_tokens = len(noise_content.split())
        
        # Recalculate actual noise tokens from the final context
        # The noise ratio should be based on actual content, not just the generated noise
        actual_noise_tokens = max(0, total_tokens - signal_tokens)
        
        signal_ratio = signal_tokens / total_tokens if total_tokens > 0 else 0.0
        
        return ContextStats(
            total_tokens=total_tokens,
            signal_tokens=signal_tokens,
            noise_tokens=actual_noise_tokens,
            signal_ratio=signal_ratio,
            conflict_count=0,  # No conflicts in signal drowning
            instruction_positions=instruction_positions
        )
    
    def _initialize_noise_templates(self) -> Dict[NoiseType, List[str]]:
        """Initialize templates for different types of noise content."""
        return {
            NoiseType.LOGS: [
                "2024-01-15 10:23:45 INFO: System startup completed successfully. All services are running normally.",
                "2024-01-15 10:24:12 DEBUG: Database connection established. Connection pool size: 10.",
                "2024-01-15 10:24:33 WARN: High memory usage detected. Current usage: 85% of available memory.",
                "2024-01-15 10:25:01 ERROR: Failed to connect to external API. Retrying in 30 seconds.",
                "2024-01-15 10:25:45 INFO: Cache cleared successfully. Performance should improve.",
            ],
            NoiseType.DOCUMENTATION: [
                "The system architecture follows a microservices pattern with REST API endpoints. Each service is independently deployable and scalable.",
                "Configuration parameters can be set via environment variables or configuration files. Default values are provided for all optional parameters.",
                "The authentication system supports OAuth 2.0, JWT tokens, and API keys. Rate limiting is enforced per user and per endpoint.",
                "Data persistence is handled through PostgreSQL for relational data and Redis for caching. Backup procedures run daily at 2 AM UTC.",
                "Monitoring and alerting are configured through Prometheus and Grafana. Custom metrics can be added via the metrics API.",
            ],
            NoiseType.CONVERSATIONS: [
                "User: How do I reset my password? Agent: You can reset your password by clicking the 'Forgot Password' link on the login page.",
                "User: The system is running slowly today. Agent: We're aware of performance issues and are working on a fix. Expected resolution in 2 hours.",
                "User: Can I export my data? Agent: Yes, you can export your data in CSV or JSON format from the settings page.",
                "User: Is there a mobile app available? Agent: The mobile app is currently in beta testing. Public release is planned for next quarter.",
                "User: How do I contact support? Agent: You can reach support via email at support@example.com or through the in-app chat feature.",
            ],
            NoiseType.CODE: [
                "def process_data(input_data): return [item.strip().lower() for item in input_data if item]",
                "class DataProcessor: def __init__(self): self.cache = {} def process(self, data): return self.transform(data)",
                "async function fetchUserData(userId) { const response = await fetch(`/api/users/${userId}`); return response.json(); }",
                "SELECT u.name, u.email, p.title FROM users u JOIN profiles p ON u.id = p.user_id WHERE u.active = true;",
                "import pandas as pd; df = pd.read_csv('data.csv'); result = df.groupby('category').sum()",
            ],
            NoiseType.DATA: [
                "Customer ID: 12345, Name: John Smith, Email: john.smith@email.com, Registration Date: 2023-05-15",
                "Product: Widget A, Price: $29.99, Stock: 150 units, Category: Electronics, Supplier: TechCorp",
                "Order #ORD-2024-001, Items: 3, Total: $89.97, Status: Shipped, Tracking: 1Z999AA1234567890",
                "Temperature: 22.5°C, Humidity: 65%, Pressure: 1013.25 hPa, Wind Speed: 12 km/h, Timestamp: 2024-01-15T10:30:00Z",
                "User Session: sess_abc123, Duration: 25 minutes, Pages Viewed: 8, Bounce Rate: 0%, Conversion: Yes",
            ]
        }
    
    def _customize_template_high_realism(self, template: str, domain: str) -> str:
        """Customize template for high realism by adding domain-specific details."""
        domain_terms = {
            "healthcare": ["patient", "diagnosis", "treatment", "medical", "clinical"],
            "finance": ["transaction", "account", "balance", "payment", "investment"],
            "ecommerce": ["product", "order", "customer", "inventory", "shipping"],
            "education": ["student", "course", "assignment", "grade", "curriculum"],
            "general": ["system", "process", "data", "user", "service"]
        }
        
        terms = domain_terms.get(domain, domain_terms["general"])
        # Add domain-specific terms to make it more realistic
        domain_term = random.choice(terms)
        return template.replace("system", domain_term).replace("data", f"{domain} data")
    
    def _customize_template_medium_realism(self, template: str, domain: str) -> str:
        """Customize template for medium realism."""
        return template.replace("example.com", f"{domain}.com")
    
    def _customize_template_low_realism(self, template: str, domain: str) -> str:
        """Customize template for low realism - minimal changes."""
        return template
    
    def _generate_generic_noise(self, realism: RealismLevel, domain: str, max_length: int = None) -> str:
        """Generate generic noise content when no templates are available."""
        generic_phrases = [
            "The system processes information according to established protocols.",
            "Data validation ensures integrity and consistency across all operations.",
            "Performance monitoring indicates normal operational parameters.",
            "Configuration settings have been optimized for current workload.",
            "Regular maintenance procedures are scheduled during off-peak hours."
        ]
        
        phrase = random.choice(generic_phrases)
        
        if realism == RealismLevel.HIGH:
            phrase = phrase.replace("system", f"{domain} system")
        
        # Truncate if max_length is specified
        if max_length is not None:
            words = phrase.split()
            if len(words) > max_length:
                words = words[:max_length]
                phrase = " ".join(words)
        
        return phrase