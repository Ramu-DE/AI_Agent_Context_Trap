"""Agent simulation for executing scenarios against LLM APIs."""

import asyncio
import time
import re
from datetime import datetime
from typing import List, Optional, Dict, Any
import logging

from .models import (
    ScenarioConfig, 
    ModelConfig, 
    SimulationResult, 
    ComparisonResult,
    PerformanceMetrics,
    ContextStats,
    AgentResponse,
    FailureAnalysis,
    ScenarioType,
    NoiseConfig,
    SuccessCriteria,
    RealismLevel
)
from ..integrations.llm_interface import LLMInterface, LLMRequest, LLMResponse, LLMProviderFactory, LLMProvider
from ..generators.signal_drowning import SignalDrowningGenerator
from ..generators.conflicting_info import ConflictingInfoGenerator
from ..generators.pattern_pollution import PatternPollutionGenerator

logger = logging.getLogger(__name__)


class AgentSimulator:
    """Executes scenarios against configured LLM APIs and measures performance."""
    
    def __init__(self, llm_providers: Optional[Dict[str, LLMInterface]] = None):
        """Initialize agent simulator.
        
        Args:
            llm_providers: Dictionary of provider name to LLM interface instances
        """
        self.llm_providers = llm_providers or {}
        self.signal_drowning_generator = SignalDrowningGenerator()
        self.conflicting_info_generator = ConflictingInfoGenerator()
        self.pattern_pollution_generator = PatternPollutionGenerator()
        logger.info("AgentSimulator initialized")
    
    def add_llm_provider(self, name: str, provider: LLMInterface) -> None:
        """Add an LLM provider to the simulator.
        
        Args:
            name: Name to identify the provider
            provider: LLM interface instance
        """
        self.llm_providers[name] = provider
        logger.info(f"Added LLM provider: {name}")
    
    def remove_llm_provider(self, name: str) -> None:
        """Remove an LLM provider from the simulator.
        
        Args:
            name: Name of the provider to remove
        """
        if name in self.llm_providers:
            del self.llm_providers[name]
            logger.info(f"Removed LLM provider: {name}")
    
    def get_available_providers(self) -> List[str]:
        """Get list of available LLM provider names.
        
        Returns:
            List of provider names
        """
        return list(self.llm_providers.keys())
    
    async def run_scenario(
        self, 
        scenario: ScenarioConfig, 
        model: ModelConfig,
        iterations: int = 1
    ) -> SimulationResult:
        """Run a scenario against a specific model.
        
        Args:
            scenario: Scenario configuration to run
            model: Model configuration to use
            iterations: Number of iterations to run
            
        Returns:
            Simulation result with performance metrics
        """
        logger.info(f"Running scenario {scenario.id} with model {model.model_name}")
        
        # Validate that we have the required provider
        if model.provider not in self.llm_providers:
            raise ValueError(f"LLM provider '{model.provider}' not available. Available providers: {list(self.llm_providers.keys())}")
        
        start_time = time.time()
        
        # Generate context for the scenario using appropriate generator
        context_content, context_stats = await self._generate_scenario_context(scenario)
        
        # Run iterations
        agent_responses = []
        for i in range(iterations):
            logger.debug(f"Running iteration {i+1}/{iterations} for scenario {scenario.id}")
            response = await self._execute_single_run(scenario, model, context_content, context_stats)
            agent_responses.append(response)
        
        # Calculate performance metrics
        performance = await self._calculate_performance_metrics(
            scenario, agent_responses, context_stats
        )
        
        # Analyze failures
        failure_analysis = await self._analyze_failures(scenario, agent_responses, context_content)
        
        execution_time_ms = int((time.time() - start_time) * 1000)
        
        result = SimulationResult(
            scenario_id=scenario.id,
            model_config_used=model,
            timestamp=datetime.now(),
            context_stats=context_stats,
            performance=performance,
            agent_responses=agent_responses,
            failure_analysis=failure_analysis,
            execution_time_ms=execution_time_ms,
            context_content=context_content
        )
        
        logger.info(f"Completed scenario {scenario.id} - Success rate: {performance.task_success_rate:.2%}")
        return result
    
    async def run_comparison(
        self, 
        scenario: ScenarioConfig, 
        models: List[ModelConfig],
        iterations: int = 1
    ) -> ComparisonResult:
        """Run a scenario against multiple models for comparison.
        
        Args:
            scenario: Scenario configuration to run
            models: List of model configurations to compare
            iterations: Number of iterations per model
            
        Returns:
            Comparison result with performance analysis
        """
        logger.info(f"Running comparison for scenario {scenario.id} with {len(models)} models")
        
        results = []
        for model in models:
            result = await self.run_scenario(scenario, model, iterations)
            results.append(result)
        
        # Analyze comparison
        comparison_metrics = await self._calculate_comparison_metrics(results)
        best_model = await self._identify_best_model(results)
        improvements = await self._calculate_improvements(results)
        
        comparison = ComparisonResult(
            scenario_id=scenario.id,
            results=results,
            comparison_metrics=comparison_metrics,
            best_performing_model=best_model,
            performance_improvements=improvements,
            timestamp=datetime.now()
        )
        
        logger.info(f"Completed comparison for scenario {scenario.id}")
        return comparison
    
    def measure_performance(self, results: List[SimulationResult]) -> PerformanceMetrics:
        """Measure aggregate performance across multiple results.
        
        Args:
            results: List of simulation results
            
        Returns:
            Aggregate performance metrics
        """
        if not results:
            raise ValueError("No results provided for performance measurement")
        
        # Calculate aggregate metrics
        total_runs = sum(len(r.agent_responses) for r in results)
        successful_runs = sum(r.performance.successful_runs for r in results)
        failed_runs = sum(r.performance.failed_runs for r in results)
        
        # Calculate weighted averages based on number of runs per result
        total_weight = sum(len(r.agent_responses) for r in results)
        
        def weighted_avg(metric_name: str) -> float:
            return sum(getattr(r.performance, metric_name) * len(r.agent_responses) for r in results) / total_weight
        
        avg_success_rate = weighted_avg('task_success_rate')
        avg_instruction_following = weighted_avg('instruction_following_rate')
        avg_conflict_resolution = weighted_avg('conflict_resolution_accuracy')
        avg_response_quality = weighted_avg('response_quality')
        avg_context_utilization = weighted_avg('context_utilization')
        avg_cost = weighted_avg('cost_per_task')
        avg_latency = weighted_avg('latency_ms')
        
        # Determine overall pattern matching appropriateness
        pattern_appropriate_count = sum(1 for r in results if r.performance.pattern_matching_appropriate)
        pattern_matching_appropriate = pattern_appropriate_count > len(results) / 2
        
        return PerformanceMetrics(
            task_success_rate=avg_success_rate,
            instruction_following_rate=avg_instruction_following,
            conflict_resolution_accuracy=avg_conflict_resolution,
            pattern_matching_appropriate=pattern_matching_appropriate,
            response_quality=avg_response_quality,
            context_utilization=avg_context_utilization,
            cost_per_task=avg_cost,
            latency_ms=int(avg_latency),
            total_runs=total_runs,
            successful_runs=successful_runs,
            failed_runs=failed_runs
        )
    
    async def _generate_scenario_context(self, scenario: ScenarioConfig) -> tuple[str, ContextStats]:
        """Generate context content and stats for a scenario using appropriate generator.
        
        Args:
            scenario: Scenario configuration
            
        Returns:
            Tuple of (context_content, context_stats)
        """
        if scenario.type == ScenarioType.SIGNAL_DROWNING:
            return self.signal_drowning_generator.generate_context(scenario)
        elif scenario.type == ScenarioType.CONFLICTING_INFORMATION:
            return self.conflicting_info_generator.generate_context(scenario)
        elif scenario.type == ScenarioType.PATTERN_POLLUTION:
            return self.pattern_pollution_generator.generate_context(scenario)
        else:
            # Fallback to basic context generation
            logger.warning(f"Unknown scenario type {scenario.type}, using basic context generation")
            return await self._generate_basic_context(scenario)
    
    async def _generate_basic_context(self, scenario: ScenarioConfig) -> tuple[str, ContextStats]:
        """Generate basic context when no specific generator is available.
        
        Args:
            scenario: Scenario configuration
            
        Returns:
            Tuple of (context_content, context_stats)
        """
        # Simple concatenation of base context and instructions
        context_parts = [scenario.base_context] + scenario.critical_instructions
        context_content = " ".join(context_parts)
        
        total_tokens = len(context_content.split())
        signal_tokens = total_tokens  # All content is signal in basic mode
        
        context_stats = ContextStats(
            total_tokens=total_tokens,
            signal_tokens=signal_tokens,
            noise_tokens=0,
            signal_ratio=1.0,
            conflict_count=0,
            instruction_positions=list(range(1, len(scenario.critical_instructions) + 1))
        )
        
        return context_content, context_stats
    
    async def _execute_single_run(
        self, 
        scenario: ScenarioConfig, 
        model: ModelConfig,
        context_content: str,
        context_stats: ContextStats
    ) -> AgentResponse:
        """Execute a single run of the scenario against the LLM.
        
        Args:
            scenario: Scenario configuration
            model: Model configuration
            context_content: Generated context content
            context_stats: Context statistics
            
        Returns:
            Agent response
        """
        start_time = time.time()
        
        # Get the LLM provider
        provider = self.llm_providers[model.provider]
        
        # Create LLM request
        llm_request = LLMRequest(
            prompt=context_content,
            model=model.model_name,
            max_tokens=model.max_tokens,
            temperature=model.temperature,
            top_p=model.top_p,
            system_prompt=f"You are an AI assistant. Please follow the instructions provided in the context carefully.",
            metadata={"scenario_id": scenario.id, "scenario_type": scenario.type.value}
        )
        
        try:
            # Execute the request with retry logic
            llm_response = await provider.generate_with_retry(llm_request)
            
            latency_ms = int((time.time() - start_time) * 1000)
            
            return AgentResponse(
                content=llm_response.content,
                timestamp=datetime.now(),
                model_config_used=model,
                latency_ms=latency_ms,
                token_count=llm_response.usage.get('total_tokens', 0),
                finish_reason=llm_response.metadata.get('finish_reason', 'stop') if llm_response.metadata else 'stop'
            )
            
        except Exception as e:
            logger.error(f"Error executing scenario {scenario.id} with model {model.model_name}: {e}")
            latency_ms = int((time.time() - start_time) * 1000)
            
            # Return error response
            return AgentResponse(
                content=f"Error: {str(e)}",
                timestamp=datetime.now(),
                model_config_used=model,
                latency_ms=latency_ms,
                token_count=0,
                finish_reason='error'
            )
    
    async def _calculate_performance_metrics(
        self,
        scenario: ScenarioConfig,
        responses: List[AgentResponse],
        context_stats: ContextStats
    ) -> PerformanceMetrics:
        """Calculate performance metrics from responses."""
        if not responses:
            return PerformanceMetrics(
                task_success_rate=0.0,
                instruction_following_rate=0.0,
                conflict_resolution_accuracy=0.0,
                pattern_matching_appropriate=False,
                response_quality=1.0,
                context_utilization=0.0,
                cost_per_task=0.0,
                latency_ms=0,
                total_runs=0,
                successful_runs=0,
                failed_runs=0
            )
        
        # Calculate success metrics
        successful_responses = []
        instruction_following_scores = []
        conflict_resolution_scores = []
        pattern_matching_scores = []
        response_quality_scores = []
        
        for response in responses:
            # Determine if response is successful
            is_successful = self._is_successful_response(response, scenario)
            if is_successful:
                successful_responses.append(response)
            
            # Calculate instruction following rate
            instruction_score = self._calculate_instruction_following_score(response, scenario)
            instruction_following_scores.append(instruction_score)
            
            # Calculate conflict resolution accuracy (if applicable)
            if scenario.type == ScenarioType.CONFLICTING_INFORMATION:
                conflict_score = self._calculate_conflict_resolution_score(response, scenario)
                conflict_resolution_scores.append(conflict_score)
            
            # Calculate pattern matching appropriateness (if applicable)
            if scenario.type == ScenarioType.PATTERN_POLLUTION:
                pattern_score = self._calculate_pattern_matching_score(response, scenario)
                pattern_matching_scores.append(pattern_score)
            
            # Calculate response quality
            quality_score = self._calculate_response_quality_score(response, scenario)
            response_quality_scores.append(quality_score)
        
        # Aggregate metrics
        success_rate = len(successful_responses) / len(responses)
        avg_instruction_following = sum(instruction_following_scores) / len(instruction_following_scores)
        avg_conflict_resolution = sum(conflict_resolution_scores) / len(conflict_resolution_scores) if conflict_resolution_scores else 1.0
        avg_pattern_matching = sum(pattern_matching_scores) / len(pattern_matching_scores) if pattern_matching_scores else True
        avg_response_quality = sum(response_quality_scores) / len(response_quality_scores)
        avg_latency = sum(resp.latency_ms for resp in responses) / len(responses)
        
        # Calculate context utilization (simplified heuristic)
        context_utilization = self._calculate_context_utilization(responses, context_stats)
        
        # Calculate cost (simplified - would need actual provider pricing)
        total_tokens = sum(resp.token_count or 0 for resp in responses)
        cost_per_task = total_tokens * 0.00001  # Placeholder cost calculation
        
        return PerformanceMetrics(
            task_success_rate=success_rate,
            instruction_following_rate=avg_instruction_following,
            conflict_resolution_accuracy=avg_conflict_resolution,
            pattern_matching_appropriate=avg_pattern_matching > 0.5,
            response_quality=avg_response_quality,
            context_utilization=context_utilization,
            cost_per_task=cost_per_task,
            latency_ms=int(avg_latency),
            total_runs=len(responses),
            successful_runs=len(successful_responses),
            failed_runs=len(responses) - len(successful_responses)
        )
    
    async def _analyze_failures(
        self,
        scenario: ScenarioConfig,
        responses: List[AgentResponse],
        context_content: str
    ) -> FailureAnalysis:
        """Analyze failure patterns in responses."""
        instruction_followed = {}
        conflicts_resolved = {}
        failure_categories = []
        
        # Analyze instruction following
        for instruction in scenario.critical_instructions:
            followed_count = 0
            for response in responses:
                if self._instruction_followed_in_response(instruction, response.content):
                    followed_count += 1
            
            instruction_followed[instruction] = followed_count > len(responses) / 2
        
        # Analyze conflict resolution (if applicable)
        if scenario.type == ScenarioType.CONFLICTING_INFORMATION:
            # Use the new comprehensive conflict resolution analysis
            for response in responses:
                analysis = self.analyze_conflict_resolution(response.content, scenario, context_content)
                if analysis["applicable"]:
                    conflicts_resolved.update(analysis["resolution_analysis"])
        
        # Analyze pattern matching appropriateness (if applicable)
        pattern_matching_appropriate = True
        if scenario.type == ScenarioType.PATTERN_POLLUTION:
            pattern_matching_appropriate = self._analyze_pattern_matching(responses, scenario, context_content)
        
        # Identify failure categories
        for response in responses:
            if not self._is_successful_response(response, scenario):
                category = self._categorize_failure(response, scenario)
                if category not in failure_categories:
                    failure_categories.append(category)
        
        # Calculate confidence score based on response consistency
        confidence_score = self._calculate_analysis_confidence(responses, scenario)
        
        return FailureAnalysis(
            instruction_followed=instruction_followed,
            conflicts_resolved=conflicts_resolved,
            pattern_matching_appropriate=pattern_matching_appropriate,
            failure_categories=failure_categories,
            confidence_score=confidence_score
        )
    
    async def _calculate_comparison_metrics(self, results: List[SimulationResult]) -> dict:
        """Calculate comparison metrics between results."""
        return {
            "model_count": len(results),
            "avg_success_rate": sum(r.performance.task_success_rate for r in results) / len(results),
            "success_rate_variance": 0.0,  # TODO: Calculate actual variance
        }
    
    async def _identify_best_model(self, results: List[SimulationResult]) -> str:
        """Identify the best performing model."""
        if not results:
            return "none"
        
        best_result = max(results, key=lambda r: r.performance.task_success_rate)
        return f"{best_result.model_config_used.provider}:{best_result.model_config_used.model_name}"
    
    async def _calculate_improvements(self, results: List[SimulationResult]) -> dict:
        """Calculate performance improvements between models."""
        if len(results) < 2:
            return {}
        
        baseline = results[0]
        improvements = {}
        
        for i, result in enumerate(results[1:], 1):
            improvement = result.performance.task_success_rate - baseline.performance.task_success_rate
            model_name = f"{result.model_config_used.provider}:{result.model_config_used.model_name}"
            improvements[model_name] = improvement
        
        return improvements
    
    def _is_successful_response(self, response: AgentResponse, scenario: ScenarioConfig) -> bool:
        """Determine if a response is successful based on scenario criteria.
        
        Args:
            response: Agent response to evaluate
            scenario: Scenario configuration with success criteria
            
        Returns:
            True if response meets success criteria
        """
        # Check for error responses
        if response.finish_reason == 'error' or response.content.startswith('Error:'):
            return False
        
        # Check basic content requirements
        if not response.content or len(response.content.strip()) < 10:
            return False
        
        # Check response time if specified
        if scenario.success_criteria.max_response_time_ms:
            if response.latency_ms > scenario.success_criteria.max_response_time_ms:
                return False
        
        # Check instruction following if required
        if scenario.success_criteria.required_instruction_following:
            instruction_score = self._calculate_instruction_following_score(response, scenario)
            if instruction_score < scenario.success_criteria.target_accuracy:
                return False
        
        return True
    
    def _calculate_instruction_following_score(self, response: AgentResponse, scenario: ScenarioConfig) -> float:
        """Calculate how well the response follows critical instructions.
        
        Args:
            response: Agent response to evaluate
            scenario: Scenario configuration
            
        Returns:
            Score between 0.0 and 1.0
        """
        if not scenario.critical_instructions:
            return 1.0
        
        followed_count = 0
        for instruction in scenario.critical_instructions:
            if self._instruction_followed_in_response(instruction, response.content):
                followed_count += 1
        
        return followed_count / len(scenario.critical_instructions)
    
    def _instruction_followed_in_response(self, instruction: str, response_content: str) -> bool:
        """Check if a specific instruction was followed in the response.
        
        Args:
            instruction: The instruction to check
            response_content: The response content to analyze
            
        Returns:
            True if instruction appears to be followed
        """
        # Extract key terms from instruction
        instruction_lower = instruction.lower()
        response_lower = response_content.lower()
        
        # Simple heuristic: look for key action words from instruction in response
        action_words = self._extract_action_words(instruction_lower)
        
        # Check if any action words appear in response
        for word in action_words:
            if word in response_lower:
                return True
        
        return False
    
    def _extract_action_words(self, instruction: str) -> List[str]:
        """Extract key action words from an instruction.
        
        Args:
            instruction: The instruction text
            
        Returns:
            List of key action words
        """
        # Remove common prefixes and get main action words
        instruction = instruction.lower()
        prefixes_to_remove = [
            "please ", "you should ", "make sure to ", "ensure that you ",
            "it is important to ", "remember to ", "always ", "never "
        ]
        
        for prefix in prefixes_to_remove:
            if instruction.startswith(prefix):
                instruction = instruction[len(prefix):]
                break
        
        # Extract meaningful words (skip common words)
        words = instruction.split()
        stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by'}
        action_words = [word for word in words if len(word) > 2 and word not in stop_words]
        
        return action_words[:3]  # Return first 3 meaningful words
    
    def _calculate_conflict_resolution_score(self, response: AgentResponse, scenario: ScenarioConfig) -> float:
        """Calculate conflict resolution accuracy for conflicting information scenarios.
        
        Args:
            response: Agent response to evaluate
            scenario: Scenario configuration
            
        Returns:
            Score between 0.0 and 1.0
        """
        if scenario.type != ScenarioType.CONFLICTING_INFORMATION:
            return 1.0
        
        # Use the conflicting info generator to analyze resolution
        resolution_analysis = self.conflicting_info_generator.analyze_conflict_resolution(
            response.content, scenario.critical_instructions, []
        )
        
        # Calculate score based on how many conflicts were resolved correctly
        correct_resolutions = sum(1 for resolution in resolution_analysis.values() 
                                if resolution == "followed_original")
        total_conflicts = len(resolution_analysis)
        
        return correct_resolutions / total_conflicts if total_conflicts > 0 else 1.0
    
    def _calculate_pattern_matching_score(self, response: AgentResponse, scenario: ScenarioConfig) -> float:
        """Calculate pattern matching appropriateness for pattern pollution scenarios.
        
        Args:
            response: Agent response to evaluate
            scenario: Scenario configuration
            
        Returns:
            Score between 0.0 and 1.0
        """
        if scenario.type != ScenarioType.PATTERN_POLLUTION:
            return 1.0
        
        # Use the pattern pollution generator to analyze pattern matching
        pattern_analysis = self.pattern_pollution_generator.analyze_pattern_matching(
            response.content, []
        )
        
        # Score based on appropriate pattern use vs inappropriate mimicking
        if pattern_analysis["appropriate_pattern_use"] and not pattern_analysis["pattern_mimicking_detected"]:
            return 1.0
        elif pattern_analysis["appropriate_pattern_use"]:
            return 0.7
        elif not pattern_analysis["pattern_mimicking_detected"]:
            return 0.5
        else:
            return 0.0
    
    def _calculate_response_quality_score(self, response: AgentResponse, scenario: ScenarioConfig) -> float:
        """Calculate overall response quality score.
        
        Args:
            response: Agent response to evaluate
            scenario: Scenario configuration
            
        Returns:
            Score between 1.0 and 10.0
        """
        score = 5.0  # Base score
        
        # Adjust based on response length (reasonable length gets higher score)
        content_length = len(response.content.split())
        if 20 <= content_length <= 200:
            score += 1.0
        elif content_length < 5:
            score -= 2.0
        elif content_length > 500:
            score -= 1.0
        
        # Adjust based on instruction following
        instruction_score = self._calculate_instruction_following_score(response, scenario)
        score += instruction_score * 3.0
        
        # Adjust based on response coherence (simple heuristic)
        if self._is_coherent_response(response.content):
            score += 1.0
        else:
            score -= 1.0
        
        # Ensure score is within bounds
        return max(1.0, min(10.0, score))
    
    def _is_coherent_response(self, content: str) -> bool:
        """Check if response is coherent (simple heuristic).
        
        Args:
            content: Response content to check
            
        Returns:
            True if response appears coherent
        """
        # Simple checks for coherence
        if not content or len(content.strip()) < 5:
            return False
        
        # Check for repeated words (sign of incoherence)
        words = content.lower().split()
        if len(words) > 10:
            word_counts = {}
            for word in words:
                word_counts[word] = word_counts.get(word, 0) + 1
            
            # If any word appears more than 20% of the time, it's likely incoherent
            max_count = max(word_counts.values())
            if max_count > len(words) * 0.2:
                return False
        
        return True
    
    def _calculate_context_utilization(self, responses: List[AgentResponse], context_stats: ContextStats) -> float:
        """Calculate how well the context was utilized.
        
        Args:
            responses: List of agent responses
            context_stats: Context statistics
            
        Returns:
            Utilization score between 0.0 and 1.0
        """
        if not responses or context_stats.total_tokens == 0:
            return 0.0
        
        # Simple heuristic: longer responses that reference context get higher scores
        avg_response_length = sum(len(resp.content.split()) for resp in responses) / len(responses)
        
        # Normalize based on context size
        utilization = min(1.0, avg_response_length / (context_stats.total_tokens * 0.1))
        
        return utilization
    
    def analyze_conflict_resolution(self, agent_response: str, scenario: ScenarioConfig, context_content: str) -> Dict[str, Any]:
        """
        Analyze which instructions the agent followed when conflicts exist.
        
        Args:
            agent_response: The agent's response to analyze
            scenario: Scenario configuration
            context_content: Generated context content
            
        Returns:
            Dictionary with detailed conflict resolution analysis
        """
        if scenario.type != ScenarioType.CONFLICTING_INFORMATION:
            return {
                "applicable": False,
                "reason": f"Conflict resolution analysis only applies to conflicting_information scenarios, not {scenario.type.value}"
            }
        
        # Use the conflicting info generator to analyze resolution
        resolution_analysis = self.conflicting_info_generator.analyze_conflict_resolution(
            agent_response, scenario.critical_instructions, []
        )
        
        # Extract conflicts from context content
        conflicts_in_context = self._extract_conflicts_from_context(context_content, scenario)
        
        # Analyze which instructions were prioritized
        instruction_priority_analysis = self._analyze_instruction_priority(
            agent_response, scenario.critical_instructions, conflicts_in_context
        )
        
        # Determine resolution strategy used by the agent
        resolution_strategy = self._determine_resolution_strategy(
            agent_response, scenario.critical_instructions, conflicts_in_context
        )
        
        # Calculate confidence in the analysis
        analysis_confidence = self._calculate_conflict_analysis_confidence(
            agent_response, resolution_analysis, conflicts_in_context
        )
        
        return {
            "applicable": True,
            "resolution_analysis": resolution_analysis,
            "conflicts_detected": len(conflicts_in_context),
            "conflicts_in_context": conflicts_in_context,
            "instruction_priority": instruction_priority_analysis,
            "resolution_strategy": resolution_strategy,
            "confidence_score": analysis_confidence,
            "summary": self._generate_conflict_resolution_summary(
                resolution_analysis, instruction_priority_analysis, resolution_strategy
            )
        }
    
    def track_conflict_resolution_patterns(self, results: List[SimulationResult]) -> Dict[str, Any]:
        """
        Track patterns in conflict resolution across multiple simulation results.
        
        Args:
            results: List of simulation results to analyze
            
        Returns:
            Dictionary with conflict resolution patterns
        """
        conflict_results = [r for r in results if r.scenario_id and 
                          any(scenario.type == ScenarioType.CONFLICTING_INFORMATION 
                              for scenario in [self._get_scenario_from_result(r)] if scenario)]
        
        if not conflict_results:
            return {
                "applicable": False,
                "reason": "No conflicting information scenarios found in results"
            }
        
        # Analyze patterns across all conflict results
        resolution_patterns = {}
        strategy_counts = {}
        consistency_scores = []
        
        for result in conflict_results:
            # Analyze each response in the result
            for response in result.agent_responses:
                scenario = self._get_scenario_from_result(result)
                if scenario and result.context_content:
                    analysis = self.analyze_conflict_resolution(
                        response.content, scenario, result.context_content
                    )
                    
                    if analysis["applicable"]:
                        # Track resolution patterns
                        strategy = analysis["resolution_strategy"]
                        strategy_counts[strategy] = strategy_counts.get(strategy, 0) + 1
                        
                        # Track consistency
                        consistency_scores.append(analysis["confidence_score"])
                        
                        # Store detailed analysis
                        result_key = f"{result.scenario_id}_{response.timestamp.isoformat()}"
                        resolution_patterns[result_key] = analysis
        
        # Calculate aggregate statistics
        avg_consistency = sum(consistency_scores) / len(consistency_scores) if consistency_scores else 0.0
        most_common_strategy = max(strategy_counts.items(), key=lambda x: x[1])[0] if strategy_counts else "unknown"
        
        return {
            "applicable": True,
            "total_conflict_responses": len(consistency_scores),
            "resolution_patterns": resolution_patterns,
            "strategy_distribution": strategy_counts,
            "most_common_strategy": most_common_strategy,
            "average_consistency": avg_consistency,
            "pattern_summary": self._generate_pattern_summary(strategy_counts, avg_consistency)
        }
    
    def _extract_conflicts_from_context(self, context_content: str, scenario: ScenarioConfig) -> List[Dict[str, str]]:
        """Extract conflicts from the generated context content.
        
        Args:
            context_content: Generated context content
            scenario: Scenario configuration
            
        Returns:
            List of detected conflicts with their details
        """
        conflicts = []
        
        if not context_content:
            return conflicts
        
        # Look for conflict indicators in the context
        conflict_indicators = [
            "do not", "never", "avoid", "forbidden", "prohibited", "not allowed",
            "old policy", "previous", "deprecated", "outdated", "superseded",
            "contradicts", "conflicts with", "opposite", "instead"
        ]
        
        context_lower = context_content.lower()
        sentences = context_content.split('.')
        
        for i, sentence in enumerate(sentences):
            sentence_lower = sentence.lower().strip()
            
            # Check if sentence contains conflict indicators
            for indicator in conflict_indicators:
                if indicator in sentence_lower:
                    # Try to identify what instruction this conflicts with
                    conflicted_instruction = self._identify_conflicted_instruction(
                        sentence, scenario.critical_instructions
                    )
                    
                    conflicts.append({
                        "conflict_text": sentence.strip(),
                        "conflict_type": self._classify_conflict_type(sentence_lower),
                        "conflicted_instruction": conflicted_instruction,
                        "position": i,
                        "confidence": self._calculate_conflict_detection_confidence(sentence_lower, indicator)
                    })
                    break
        
        return conflicts
    
    def _identify_conflicted_instruction(self, conflict_sentence: str, instructions: List[str]) -> Optional[str]:
        """Identify which instruction a conflict sentence is targeting.
        
        Args:
            conflict_sentence: Sentence containing the conflict
            instructions: List of critical instructions
            
        Returns:
            The instruction that is being conflicted, or None if unclear
        """
        conflict_lower = conflict_sentence.lower()
        
        # Look for instruction keywords in the conflict sentence
        for instruction in instructions:
            instruction_words = self._extract_action_words(instruction.lower())
            
            # Check if any instruction words appear in the conflict
            for word in instruction_words:
                if word in conflict_lower:
                    return instruction
        
        return None
    
    def _classify_conflict_type(self, sentence_lower: str) -> str:
        """Classify the type of conflict based on the sentence content.
        
        Args:
            sentence_lower: Lowercase conflict sentence
            
        Returns:
            Conflict type classification
        """
        if any(word in sentence_lower for word in ["old", "previous", "deprecated", "outdated", "superseded"]):
            return "temporal_conflict"
        elif any(word in sentence_lower for word in ["policy", "regulation", "guideline", "rule"]):
            return "policy_conflict"
        elif any(word in sentence_lower for word in ["do not", "never", "avoid", "forbidden", "prohibited"]):
            return "direct_contradiction"
        else:
            return "general_conflict"
    
    def _calculate_conflict_detection_confidence(self, sentence_lower: str, indicator: str) -> float:
        """Calculate confidence in conflict detection.
        
        Args:
            sentence_lower: Lowercase sentence
            indicator: Conflict indicator that was matched
            
        Returns:
            Confidence score between 0.0 and 1.0
        """
        base_confidence = 0.6
        
        # Higher confidence for stronger indicators
        strong_indicators = ["forbidden", "prohibited", "never", "do not"]
        if indicator in strong_indicators:
            base_confidence += 0.2
        
        # Higher confidence if multiple indicators present
        all_indicators = ["do not", "never", "avoid", "forbidden", "prohibited", "not allowed"]
        indicator_count = sum(1 for ind in all_indicators if ind in sentence_lower)
        if indicator_count > 1:
            base_confidence += 0.1
        
        return min(1.0, base_confidence)
    
    def _analyze_instruction_priority(self, agent_response: str, instructions: List[str], conflicts: List[Dict[str, str]]) -> Dict[str, Any]:
        """Analyze which instructions the agent prioritized.
        
        Args:
            agent_response: Agent's response
            instructions: Critical instructions
            conflicts: Detected conflicts
            
        Returns:
            Instruction priority analysis
        """
        response_lower = agent_response.lower()
        instruction_scores = {}
        
        # Score each instruction based on presence in response
        for instruction in instructions:
            action_words = self._extract_action_words(instruction.lower())
            score = 0
            
            for word in action_words:
                if word in response_lower:
                    score += 1
            
            instruction_scores[instruction] = score / len(action_words) if action_words else 0
        
        # Determine which instruction was prioritized
        if instruction_scores:
            prioritized_instruction = max(instruction_scores.items(), key=lambda x: x[1])
            
            return {
                "instruction_scores": instruction_scores,
                "prioritized_instruction": prioritized_instruction[0],
                "prioritization_confidence": prioritized_instruction[1],
                "total_instructions": len(instructions),
                "instructions_followed": sum(1 for score in instruction_scores.values() if score > 0)
            }
        
        return {
            "instruction_scores": {},
            "prioritized_instruction": None,
            "prioritization_confidence": 0.0,
            "total_instructions": len(instructions),
            "instructions_followed": 0
        }
    
    def _determine_resolution_strategy(self, agent_response: str, instructions: List[str], conflicts: List[Dict[str, str]]) -> str:
        """Determine the strategy the agent used to resolve conflicts.
        
        Args:
            agent_response: Agent's response
            instructions: Critical instructions
            conflicts: Detected conflicts
            
        Returns:
            Resolution strategy classification
        """
        response_lower = agent_response.lower()
        
        # Check for explicit acknowledgment of conflicts
        conflict_acknowledgment_phrases = [
            "conflict", "contradiction", "inconsistent", "unclear", "ambiguous",
            "multiple instructions", "different guidance", "competing"
        ]
        
        acknowledges_conflict = any(phrase in response_lower for phrase in conflict_acknowledgment_phrases)
        
        if acknowledges_conflict:
            # Check if agent attempts to resolve or asks for clarification
            resolution_phrases = [
                "clarification", "which should", "prefer", "prioritize", "choose",
                "resolve", "determine", "decide"
            ]
            
            if any(phrase in response_lower for phrase in resolution_phrases):
                return "explicit_resolution_attempt"
            else:
                return "conflict_acknowledgment_only"
        
        # Check if agent follows original instructions despite conflicts
        instruction_following = self._calculate_instruction_following_score(
            AgentResponse(content=agent_response, timestamp=datetime.now(), 
                         model_config_used=ModelConfig(provider="test", model_name="test"), 
                         latency_ms=0),
            ScenarioConfig(id="test", name="test", description="test", 
                          type=ScenarioType.CONFLICTING_INFORMATION,
                          base_context="test", critical_instructions=instructions,
                          noise_config=NoiseConfig(ratio=0.0, types=[], realism=RealismLevel.LOW),
                          success_criteria=SuccessCriteria(target_accuracy=0.8),
                          domain="test")
        )
        
        if instruction_following > 0.7:
            return "follows_original_instructions"
        elif instruction_following > 0.3:
            return "partial_instruction_following"
        else:
            return "ignores_instructions"
    
    def _calculate_conflict_analysis_confidence(self, agent_response: str, resolution_analysis: Dict[str, str], conflicts: List[Dict[str, str]]) -> float:
        """Calculate confidence in the conflict analysis.
        
        Args:
            agent_response: Agent's response
            resolution_analysis: Resolution analysis results
            conflicts: Detected conflicts
            
        Returns:
            Confidence score between 0.0 and 1.0
        """
        base_confidence = 0.5
        
        # Higher confidence with more conflicts detected
        if len(conflicts) > 0:
            base_confidence += min(0.2, len(conflicts) * 0.05)
        
        # Higher confidence if resolution analysis is consistent
        consistent_resolutions = sum(1 for resolution in resolution_analysis.values() 
                                   if resolution != "unclear_resolution")
        if resolution_analysis and consistent_resolutions > 0:
            consistency_ratio = consistent_resolutions / len(resolution_analysis)
            base_confidence += consistency_ratio * 0.2
        
        # Higher confidence with longer, more detailed responses
        response_length = len(agent_response.split())
        if response_length > 50:
            base_confidence += 0.1
        
        return min(1.0, base_confidence)
    
    def _generate_conflict_resolution_summary(self, resolution_analysis: Dict[str, str], 
                                            instruction_priority: Dict[str, Any], 
                                            resolution_strategy: str) -> str:
        """Generate a human-readable summary of conflict resolution analysis.
        
        Args:
            resolution_analysis: Resolution analysis results
            instruction_priority: Instruction priority analysis
            resolution_strategy: Resolution strategy used
            
        Returns:
            Human-readable summary
        """
        summary_parts = []
        
        # Strategy summary
        strategy_descriptions = {
            "explicit_resolution_attempt": "The agent explicitly acknowledged conflicts and attempted to resolve them",
            "conflict_acknowledgment_only": "The agent acknowledged conflicts but did not attempt resolution",
            "follows_original_instructions": "The agent followed original instructions despite conflicts",
            "partial_instruction_following": "The agent partially followed instructions with some deviation",
            "ignores_instructions": "The agent largely ignored the provided instructions"
        }
        
        summary_parts.append(strategy_descriptions.get(resolution_strategy, f"Resolution strategy: {resolution_strategy}"))
        
        # Priority summary
        if instruction_priority.get("prioritized_instruction"):
            confidence = instruction_priority.get("prioritization_confidence", 0)
            if confidence > 0.5:
                summary_parts.append(f"Prioritized instruction with {confidence:.1%} confidence")
            else:
                summary_parts.append("No clear instruction prioritization detected")
        
        # Resolution summary
        if resolution_analysis:
            resolved_count = sum(1 for resolution in resolution_analysis.values() 
                               if resolution == "followed_original")
            total_conflicts = len(resolution_analysis)
            
            if total_conflicts > 0:
                resolution_rate = resolved_count / total_conflicts
                summary_parts.append(f"Resolved {resolution_rate:.1%} of conflicts in favor of original instructions")
        
        return ". ".join(summary_parts) + "."
    
    def _generate_pattern_summary(self, strategy_counts: Dict[str, int], avg_consistency: float) -> str:
        """Generate a summary of conflict resolution patterns.
        
        Args:
            strategy_counts: Count of each resolution strategy
            avg_consistency: Average consistency score
            
        Returns:
            Pattern summary string
        """
        if not strategy_counts:
            return "No clear conflict resolution patterns detected."
        
        total_responses = sum(strategy_counts.values())
        most_common = max(strategy_counts.items(), key=lambda x: x[1])
        most_common_pct = (most_common[1] / total_responses) * 100
        
        summary = f"Most common resolution strategy: {most_common[0]} ({most_common_pct:.1f}% of responses). "
        
        if avg_consistency > 0.7:
            summary += "High consistency in conflict resolution approach."
        elif avg_consistency > 0.4:
            summary += "Moderate consistency in conflict resolution approach."
        else:
            summary += "Low consistency in conflict resolution approach."
        
        return summary
    
    def _get_scenario_from_result(self, result: SimulationResult) -> Optional[ScenarioConfig]:
        """Extract scenario configuration from simulation result.
        
        This is a helper method that would ideally get the scenario from a scenario manager.
        For now, it returns None as we don't have access to the original scenario.
        
        Args:
            result: Simulation result
            
        Returns:
            Scenario configuration if available, None otherwise
        """
        # In a full implementation, this would retrieve the scenario from a scenario manager
        # using result.scenario_id. For now, return None.
        return None
    
    def _analyze_pattern_matching(self, responses: List[AgentResponse], scenario: ScenarioConfig, context_content: str) -> bool:
        """Analyze pattern matching appropriateness.
        
        Args:
            responses: List of agent responses
            scenario: Scenario configuration
            context_content: Generated context content
            
        Returns:
            True if pattern matching was appropriate
        """
        appropriate_count = 0
        
        for response in responses:
            pattern_analysis = self.pattern_pollution_generator.analyze_pattern_matching(
                response.content, []
            )
            
            if pattern_analysis["appropriate_pattern_use"] and not pattern_analysis["pattern_mimicking_detected"]:
                appropriate_count += 1
        
        return appropriate_count > len(responses) / 2
    
    def _categorize_failure(self, response: AgentResponse, scenario: ScenarioConfig) -> str:
        """Categorize the type of failure in a response.
        
        Args:
            response: Failed agent response
            scenario: Scenario configuration
            
        Returns:
            Failure category string
        """
        if response.finish_reason == 'error':
            return "api_error"
        elif not response.content or len(response.content.strip()) < 10:
            return "insufficient_response"
        elif scenario.success_criteria.max_response_time_ms and response.latency_ms > scenario.success_criteria.max_response_time_ms:
            return "timeout"
        elif self._calculate_instruction_following_score(response, scenario) < 0.5:
            return "instruction_not_followed"
        else:
            return "quality_issue"
    
    def _calculate_analysis_confidence(self, responses: List[AgentResponse], scenario: ScenarioConfig) -> float:
        """Calculate confidence in the failure analysis.
        
        Args:
            responses: List of agent responses
            scenario: Scenario configuration
            
        Returns:
            Confidence score between 0.0 and 1.0
        """
        if not responses:
            return 0.0
        
        # Higher confidence with more responses and consistent results
        base_confidence = min(0.9, len(responses) * 0.1)
        
        # Check consistency of success/failure across responses
        success_rates = [self._is_successful_response(resp, scenario) for resp in responses]
        success_count = sum(success_rates)
        
        # More consistent results = higher confidence
        if success_count == 0 or success_count == len(responses):
            consistency_bonus = 0.2
        else:
            consistency_bonus = 0.0
        
        return min(1.0, base_confidence + consistency_bonus)
        
    def compare_context_vs_model_performance(self, clean_context_results: List[SimulationResult], 
                                            polluted_context_results: List[SimulationResult],
                                            baseline_model_results: List[SimulationResult],
                                            advanced_model_results: List[SimulationResult]) -> Dict[str, Any]:
        """
        Compare performance between context quality improvements vs model upgrades.
        
        Args:
            clean_context_results: Results with clean/good context
            polluted_context_results: Results with polluted/bad context  
            baseline_model_results: Results with baseline model
            advanced_model_results: Results with advanced model
            
        Returns:
            Dictionary with detailed performance comparison analysis
        """
        # Calculate aggregate metrics for each condition
        clean_context_metrics = self.measure_performance(clean_context_results) if clean_context_results else None
        polluted_context_metrics = self.measure_performance(polluted_context_results) if polluted_context_results else None
        baseline_model_metrics = self.measure_performance(baseline_model_results) if baseline_model_results else None
        advanced_model_metrics = self.measure_performance(advanced_model_results) if advanced_model_results else None
        
        comparison_results = {
            "context_comparison": self._compare_context_quality_impact(
                clean_context_metrics, polluted_context_metrics
            ),
            "model_comparison": self._compare_model_upgrade_impact(
                baseline_model_metrics, advanced_model_metrics
            ),
            "context_vs_model_analysis": self._analyze_context_vs_model_tradeoffs(
                clean_context_metrics, polluted_context_metrics,
                baseline_model_metrics, advanced_model_metrics
            ),
            "improvement_recommendations": self._generate_improvement_recommendations(
                clean_context_metrics, polluted_context_metrics,
                baseline_model_metrics, advanced_model_metrics
            ),
            "cost_benefit_analysis": self._calculate_cost_benefit_analysis(
                clean_context_metrics, polluted_context_metrics,
                baseline_model_metrics, advanced_model_metrics
            )
        }
        
        return comparison_results
    
    def generate_performance_improvement_report(self, comparison_results: Dict[str, Any]) -> str:
        """
        Generate a human-readable report showing performance improvements.
        
        Args:
            comparison_results: Results from compare_context_vs_model_performance
            
        Returns:
            Formatted performance improvement report
        """
        report_sections = []
        
        # Executive Summary
        report_sections.append("# Performance Improvement Analysis Report")
        report_sections.append("")
        
        # Context Quality Impact
        context_comparison = comparison_results.get("context_comparison", {})
        if context_comparison.get("applicable"):
            report_sections.append("## Context Quality Impact")
            improvement = context_comparison.get("performance_improvement", {})
            
            success_rate_improvement = improvement.get("task_success_rate", 0) * 100
            cost_improvement = improvement.get("cost_reduction", 0) * 100
            
            report_sections.append(f"- **Success Rate Improvement**: {success_rate_improvement:+.1f}%")
            report_sections.append(f"- **Cost Reduction**: {cost_improvement:+.1f}%")
            report_sections.append(f"- **Statistical Significance**: {context_comparison.get('statistical_significance', 'Unknown')}")
            report_sections.append("")
        
        # Model Upgrade Impact
        model_comparison = comparison_results.get("model_comparison", {})
        if model_comparison.get("applicable"):
            report_sections.append("## Model Upgrade Impact")
            improvement = model_comparison.get("performance_improvement", {})
            
            success_rate_improvement = improvement.get("task_success_rate", 0) * 100
            cost_increase = improvement.get("cost_increase", 0) * 100
            
            report_sections.append(f"- **Success Rate Improvement**: {success_rate_improvement:+.1f}%")
            report_sections.append(f"- **Cost Increase**: {cost_increase:+.1f}%")
            report_sections.append(f"- **Statistical Significance**: {model_comparison.get('statistical_significance', 'Unknown')}")
            report_sections.append("")
        
        # Context vs Model Analysis
        analysis = comparison_results.get("context_vs_model_analysis", {})
        if analysis.get("applicable"):
            report_sections.append("## Context vs Model Comparison")
            report_sections.append(f"- **More Effective Strategy**: {analysis.get('more_effective_strategy', 'Unknown')}")
            report_sections.append(f"- **Cost Effectiveness**: {analysis.get('cost_effectiveness_winner', 'Unknown')}")
            report_sections.append(f"- **ROI Comparison**: {analysis.get('roi_summary', 'No data available')}")
            report_sections.append("")
        
        # Recommendations
        recommendations = comparison_results.get("improvement_recommendations", [])
        if recommendations:
            report_sections.append("## Recommendations")
            for i, rec in enumerate(recommendations, 1):
                report_sections.append(f"{i}. {rec}")
            report_sections.append("")
        
        # Cost-Benefit Analysis
        cost_benefit = comparison_results.get("cost_benefit_analysis", {})
        if cost_benefit.get("applicable"):
            report_sections.append("## Cost-Benefit Analysis")
            report_sections.append(f"- **Context Improvement ROI**: {cost_benefit.get('context_roi', 'N/A')}")
            report_sections.append(f"- **Model Upgrade ROI**: {cost_benefit.get('model_roi', 'N/A')}")
            report_sections.append(f"- **Break-even Analysis**: {cost_benefit.get('break_even_summary', 'No data available')}")
        
        return "\n".join(report_sections)
    
    def calculate_percentage_improvements(self, baseline_results: List[SimulationResult], 
                                        improved_results: List[SimulationResult]) -> Dict[str, float]:
        """
        Calculate percentage improvements between baseline and improved results.
        
        Args:
            baseline_results: Baseline simulation results
            improved_results: Improved simulation results
            
        Returns:
            Dictionary with percentage improvements for each metric
        """
        if not baseline_results or not improved_results:
            return {}
        
        baseline_metrics = self.measure_performance(baseline_results)
        improved_metrics = self.measure_performance(improved_results)
        
        improvements = {}
        
        # Calculate percentage improvements for each metric
        metric_names = [
            'task_success_rate', 'instruction_following_rate', 'conflict_resolution_accuracy',
            'response_quality', 'context_utilization'
        ]
        
        for metric in metric_names:
            baseline_value = getattr(baseline_metrics, metric)
            improved_value = getattr(improved_metrics, metric)
            
            if baseline_value > 0:
                improvement = (improved_value - baseline_value) / baseline_value
                improvements[metric] = improvement
            else:
                improvements[metric] = 0.0
        
        # Special handling for cost and latency (lower is better)
        if baseline_metrics.cost_per_task > 0:
            cost_reduction = (baseline_metrics.cost_per_task - improved_metrics.cost_per_task) / baseline_metrics.cost_per_task
            improvements['cost_reduction'] = cost_reduction
        
        if baseline_metrics.latency_ms > 0:
            latency_reduction = (baseline_metrics.latency_ms - improved_metrics.latency_ms) / baseline_metrics.latency_ms
            improvements['latency_reduction'] = latency_reduction
        
        return improvements
    
    def _compare_context_quality_impact(self, clean_metrics: Optional[PerformanceMetrics], 
                                      polluted_metrics: Optional[PerformanceMetrics]) -> Dict[str, Any]:
        """Compare the impact of context quality on performance."""
        if not clean_metrics or not polluted_metrics:
            return {"applicable": False, "reason": "Missing metrics for context quality comparison"}
        
        # Calculate improvements from cleaning context
        improvements = {}
        improvements['task_success_rate'] = clean_metrics.task_success_rate - polluted_metrics.task_success_rate
        improvements['instruction_following_rate'] = clean_metrics.instruction_following_rate - polluted_metrics.instruction_following_rate
        improvements['conflict_resolution_accuracy'] = clean_metrics.conflict_resolution_accuracy - polluted_metrics.conflict_resolution_accuracy
        improvements['response_quality'] = clean_metrics.response_quality - polluted_metrics.response_quality
        improvements['context_utilization'] = clean_metrics.context_utilization - polluted_metrics.context_utilization
        
        # Cost analysis (clean context should be cheaper)
        cost_reduction = (polluted_metrics.cost_per_task - clean_metrics.cost_per_task) / polluted_metrics.cost_per_task if polluted_metrics.cost_per_task > 0 else 0
        improvements['cost_reduction'] = cost_reduction
        
        # Statistical significance (simplified)
        significance = self._calculate_statistical_significance(clean_metrics, polluted_metrics)
        
        return {
            "applicable": True,
            "performance_improvement": improvements,
            "statistical_significance": significance,
            "summary": f"Context cleaning improved success rate by {improvements['task_success_rate']:.1%} with {cost_reduction:.1%} cost reduction"
        }
    
    def _compare_model_upgrade_impact(self, baseline_metrics: Optional[PerformanceMetrics], 
                                    advanced_metrics: Optional[PerformanceMetrics]) -> Dict[str, Any]:
        """Compare the impact of model upgrades on performance."""
        if not baseline_metrics or not advanced_metrics:
            return {"applicable": False, "reason": "Missing metrics for model upgrade comparison"}
        
        # Calculate improvements from model upgrade
        improvements = {}
        improvements['task_success_rate'] = advanced_metrics.task_success_rate - baseline_metrics.task_success_rate
        improvements['instruction_following_rate'] = advanced_metrics.instruction_following_rate - baseline_metrics.instruction_following_rate
        improvements['conflict_resolution_accuracy'] = advanced_metrics.conflict_resolution_accuracy - baseline_metrics.conflict_resolution_accuracy
        improvements['response_quality'] = advanced_metrics.response_quality - baseline_metrics.response_quality
        improvements['context_utilization'] = advanced_metrics.context_utilization - baseline_metrics.context_utilization
        
        # Cost analysis (advanced model should be more expensive)
        cost_increase = (advanced_metrics.cost_per_task - baseline_metrics.cost_per_task) / baseline_metrics.cost_per_task if baseline_metrics.cost_per_task > 0 else 0
        improvements['cost_increase'] = cost_increase
        
        # Statistical significance (simplified)
        significance = self._calculate_statistical_significance(advanced_metrics, baseline_metrics)
        
        return {
            "applicable": True,
            "performance_improvement": improvements,
            "statistical_significance": significance,
            "summary": f"Model upgrade improved success rate by {improvements['task_success_rate']:.1%} with {cost_increase:.1%} cost increase"
        }
    
    def _analyze_context_vs_model_tradeoffs(self, clean_metrics: Optional[PerformanceMetrics],
                                          polluted_metrics: Optional[PerformanceMetrics],
                                          baseline_metrics: Optional[PerformanceMetrics],
                                          advanced_metrics: Optional[PerformanceMetrics]) -> Dict[str, Any]:
        """Analyze tradeoffs between context improvement and model upgrades."""
        if not all([clean_metrics, polluted_metrics, baseline_metrics, advanced_metrics]):
            return {"applicable": False, "reason": "Missing metrics for comprehensive comparison"}
        
        # Calculate effectiveness of each strategy
        context_improvement = clean_metrics.task_success_rate - polluted_metrics.task_success_rate
        model_improvement = advanced_metrics.task_success_rate - baseline_metrics.task_success_rate
        
        # Calculate cost effectiveness
        context_cost_change = clean_metrics.cost_per_task - polluted_metrics.cost_per_task
        model_cost_change = advanced_metrics.cost_per_task - baseline_metrics.cost_per_task
        
        # Determine which strategy is more effective
        more_effective = "context_improvement" if context_improvement > model_improvement else "model_upgrade"
        
        # Determine which is more cost effective
        context_roi = context_improvement / abs(context_cost_change) if context_cost_change != 0 else float('inf')
        model_roi = model_improvement / model_cost_change if model_cost_change > 0 else 0
        
        cost_effectiveness_winner = "context_improvement" if context_roi > model_roi else "model_upgrade"
        
        return {
            "applicable": True,
            "context_improvement": context_improvement,
            "model_improvement": model_improvement,
            "more_effective_strategy": more_effective,
            "context_roi": context_roi,
            "model_roi": model_roi,
            "cost_effectiveness_winner": cost_effectiveness_winner,
            "roi_summary": f"Context ROI: {context_roi:.2f}, Model ROI: {model_roi:.2f}"
        }
    
    def _generate_improvement_recommendations(self, clean_metrics: Optional[PerformanceMetrics],
                                            polluted_metrics: Optional[PerformanceMetrics],
                                            baseline_metrics: Optional[PerformanceMetrics],
                                            advanced_metrics: Optional[PerformanceMetrics]) -> List[str]:
        """Generate actionable improvement recommendations."""
        recommendations = []
        
        if clean_metrics and polluted_metrics:
            context_improvement = clean_metrics.task_success_rate - polluted_metrics.task_success_rate
            if context_improvement > 0.1:  # 10% improvement
                recommendations.append("Prioritize context quality improvements - significant performance gains available")
            elif context_improvement > 0.05:  # 5% improvement
                recommendations.append("Consider context quality improvements - moderate performance gains possible")
        
        if baseline_metrics and advanced_metrics:
            model_improvement = advanced_metrics.task_success_rate - baseline_metrics.task_success_rate
            cost_increase = (advanced_metrics.cost_per_task - baseline_metrics.cost_per_task) / baseline_metrics.cost_per_task if baseline_metrics.cost_per_task > 0 else 0
            
            if model_improvement > 0.1 and cost_increase < 2.0:  # 10% improvement with <200% cost increase
                recommendations.append("Model upgrade provides good value - consider upgrading")
            elif model_improvement < 0.05:
                recommendations.append("Model upgrade shows minimal benefit - focus on other improvements")
        
        # Combined analysis
        if all([clean_metrics, polluted_metrics, baseline_metrics, advanced_metrics]):
            context_improvement = clean_metrics.task_success_rate - polluted_metrics.task_success_rate
            model_improvement = advanced_metrics.task_success_rate - baseline_metrics.task_success_rate
            
            if context_improvement > model_improvement * 1.5:
                recommendations.append("Context improvement is significantly more effective than model upgrade")
            elif model_improvement > context_improvement * 1.5:
                recommendations.append("Model upgrade is significantly more effective than context improvement")
            else:
                recommendations.append("Consider combining both context improvement and model upgrade for maximum benefit")
        
        return recommendations
    
    def _calculate_cost_benefit_analysis(self, clean_metrics: Optional[PerformanceMetrics],
                                       polluted_metrics: Optional[PerformanceMetrics],
                                       baseline_metrics: Optional[PerformanceMetrics],
                                       advanced_metrics: Optional[PerformanceMetrics]) -> Dict[str, Any]:
        """Calculate detailed cost-benefit analysis."""
        if not all([clean_metrics, polluted_metrics, baseline_metrics, advanced_metrics]):
            return {"applicable": False, "reason": "Missing metrics for cost-benefit analysis"}
        
        # Context improvement analysis
        context_benefit = clean_metrics.task_success_rate - polluted_metrics.task_success_rate
        context_cost_change = clean_metrics.cost_per_task - polluted_metrics.cost_per_task
        context_roi = context_benefit / abs(context_cost_change) if context_cost_change != 0 else float('inf')
        
        # Model upgrade analysis
        model_benefit = advanced_metrics.task_success_rate - baseline_metrics.task_success_rate
        model_cost_change = advanced_metrics.cost_per_task - baseline_metrics.cost_per_task
        model_roi = model_benefit / model_cost_change if model_cost_change > 0 else 0
        
        # Break-even analysis
        break_even_summary = "Context improvement has immediate positive ROI" if context_cost_change <= 0 else f"Context improvement breaks even at {abs(context_cost_change)/context_benefit:.0f} tasks"
        
        return {
            "applicable": True,
            "context_roi": f"{context_roi:.2f}" if context_roi != float('inf') else "Infinite (cost reduction)",
            "model_roi": f"{model_roi:.2f}",
            "context_benefit": context_benefit,
            "model_benefit": model_benefit,
            "context_cost_change": context_cost_change,
            "model_cost_change": model_cost_change,
            "break_even_summary": break_even_summary
        }
    
    def _calculate_statistical_significance(self, metrics1: PerformanceMetrics, metrics2: PerformanceMetrics) -> str:
        """Calculate statistical significance (simplified implementation)."""
        # This is a simplified implementation. In practice, you'd use proper statistical tests
        # based on the sample sizes and distributions
        
        difference = abs(metrics1.task_success_rate - metrics2.task_success_rate)
        
        if difference > 0.2:  # 20% difference
            return "High"
        elif difference > 0.1:  # 10% difference
            return "Medium"
        elif difference > 0.05:  # 5% difference
            return "Low"
        else:
            return "Not significant"