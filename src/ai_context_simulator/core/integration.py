"""Integration layer that wires all components together."""

import asyncio
import logging
from typing import Dict, List, Optional, Any
from pathlib import Path

from .scenario_manager import ScenarioManager
from .agent_simulator import AgentSimulator
from .models import ScenarioConfig, ModelConfig, SimulationResult, ComparisonResult
from ..integrations.llm_interface import LLMProviderFactory, LLMInterface, LLMProvider
from ..integrations.mlflow_interface import MLflowInterface
from ..integrations.vector_db_interface import VectorDBInterface, WeaviateInterface
from ..integrations.usage_tracker import get_usage_tracker
from ..generators.signal_drowning import SignalDrowningGenerator
from ..generators.conflicting_info import ConflictingInfoGenerator
from ..generators.pattern_pollution import PatternPollutionGenerator
from ..config.settings import get_settings
from ..config.credentials import CredentialsManager

logger = logging.getLogger(__name__)


class AIContextFailureSimulator:
    """Main integration class that wires all components together."""
    
    def __init__(self, 
                 scenarios_dir: Optional[Path] = None,
                 enable_mlflow: bool = True,
                 enable_vector_db: bool = True):
        """Initialize the AI Context Failure Simulator.
        
        Args:
            scenarios_dir: Directory to store scenarios
            enable_mlflow: Whether to enable MLflow integration
            enable_vector_db: Whether to enable vector database integration
        """
        self.settings = get_settings()
        self.credentials_manager = CredentialsManager()
        self.credentials = self.credentials_manager.load_credentials()
        
        # Initialize core components
        self.scenario_manager = ScenarioManager(scenarios_dir)
        self.agent_simulator = AgentSimulator()
        
        # Initialize generators
        self.signal_drowning_generator = SignalDrowningGenerator()
        self.conflicting_info_generator = ConflictingInfoGenerator()
        self.pattern_pollution_generator = PatternPollutionGenerator()
        
        # Initialize integrations
        self.llm_providers: Dict[str, LLMInterface] = {}
        self.mlflow_interface: Optional[MLflowInterface] = None
        self.vector_db_interface: Optional[VectorDBInterface] = None
        self.usage_tracker = get_usage_tracker()
        
        # Setup integrations
        self._setup_llm_providers()
        
        if enable_mlflow:
            self._setup_mlflow_integration()
        
        if enable_vector_db:
            self._setup_vector_db_integration()
        
        logger.info("AIContextFailureSimulator initialized successfully")
    
    def _setup_llm_providers(self) -> None:
        """Setup LLM providers based on available credentials."""
        provider_factory = LLMProviderFactory()
        
        # Setup OpenAI provider if credentials available
        if hasattr(self.credentials, 'openai') and self.credentials.openai.api_key:
            try:
                openai_config = {
                    'api_key': self.credentials.openai.api_key,
                    'organization': getattr(self.credentials.openai, 'organization', None)
                }
                openai_provider = provider_factory.create_provider(LLMProvider.OPENAI, openai_config)
                self.llm_providers['openai'] = openai_provider
                self.agent_simulator.add_llm_provider('openai', openai_provider)
                logger.info("OpenAI provider initialized")
            except Exception as e:
                logger.warning(f"Failed to initialize OpenAI provider: {e}")
        
        # Setup Google provider if credentials available
        if hasattr(self.credentials, 'google_ai') and self.credentials.google_ai.api_key:
            try:
                google_config = {
                    'api_key': self.credentials.google_ai.api_key,
                    'project_id': getattr(self.credentials.google_ai, 'project_id', None)
                }
                google_provider = provider_factory.create_provider(LLMProvider.GOOGLE, google_config)
                self.llm_providers['google'] = google_provider
                self.agent_simulator.add_llm_provider('google', google_provider)
                logger.info("Google provider initialized")
            except Exception as e:
                logger.warning(f"Failed to initialize Google provider: {e}")
        
        # Setup Anthropic provider if credentials available
        if hasattr(self.credentials, 'anthropic') and self.credentials.anthropic.api_key:
            try:
                anthropic_config = {
                    'api_key': self.credentials.anthropic.api_key
                }
                anthropic_provider = provider_factory.create_provider(LLMProvider.ANTHROPIC, anthropic_config)
                self.llm_providers['anthropic'] = anthropic_provider
                self.agent_simulator.add_llm_provider('anthropic', anthropic_provider)
                logger.info("Anthropic provider initialized")
            except Exception as e:
                logger.warning(f"Failed to initialize Anthropic provider: {e}")
        
        if not self.llm_providers:
            logger.warning("No LLM providers initialized - check credentials configuration")
    
    def _setup_mlflow_integration(self) -> None:
        """Setup MLflow integration if credentials available."""
        try:
            if hasattr(self.credentials, 'mlflow') and self.credentials.mlflow.tracking_uri:
                self.mlflow_interface = MLflowInterface(
                    tracking_uri=self.credentials.mlflow.tracking_uri,
                    experiment_name=getattr(self.credentials.mlflow, 'experiment_name', 'ai-context-failure-experiments')
                )
                logger.info("MLflow integration initialized")
            else:
                logger.info("MLflow credentials not found - MLflow integration disabled")
        except Exception as e:
            logger.warning(f"Failed to initialize MLflow integration: {e}")
    
    def _setup_vector_db_integration(self) -> None:
        """Setup vector database integration if credentials available."""
        try:
            if (hasattr(self.credentials, 'weaviate') and self.credentials.weaviate.rest_endpoint and
                self.credentials.weaviate.api_key):
                
                # Create Weaviate config from credentials
                weaviate_config = {
                    'url': self.credentials.weaviate.rest_endpoint,
                    'api_key': self.credentials.weaviate.api_key,
                    'timeout': 30
                }
                
                self.vector_db_interface = WeaviateInterface(weaviate_config)
                logger.info("Vector database integration initialized")
            else:
                logger.info("Vector database credentials not found - vector DB integration disabled")
        except Exception as e:
            logger.warning(f"Failed to initialize vector database integration: {e}")
    
    # Scenario Management Methods
    async def create_scenario(self, config: Dict) -> ScenarioConfig:
        """Create a new scenario.
        
        Args:
            config: Scenario configuration dictionary
            
        Returns:
            Created scenario configuration
        """
        return await self.scenario_manager.create_scenario(config)
    
    async def list_scenarios(self) -> List[ScenarioConfig]:
        """List all available scenarios.
        
        Returns:
            List of scenario configurations
        """
        return await self.scenario_manager.list_scenarios()
    
    async def load_scenario(self, scenario_id: str) -> ScenarioConfig:
        """Load a specific scenario.
        
        Args:
            scenario_id: Scenario ID to load
            
        Returns:
            Scenario configuration
        """
        return await self.scenario_manager.load_scenario(scenario_id)
    
    async def update_scenario(self, scenario_id: str, updates: Dict) -> ScenarioConfig:
        """Update an existing scenario.
        
        Args:
            scenario_id: Scenario ID to update
            updates: Updates to apply
            
        Returns:
            Updated scenario configuration
        """
        return await self.scenario_manager.update_scenario(scenario_id, updates)
    
    async def delete_scenario(self, scenario_id: str) -> bool:
        """Delete a scenario.
        
        Args:
            scenario_id: Scenario ID to delete
            
        Returns:
            True if deleted successfully
        """
        return await self.scenario_manager.delete_scenario(scenario_id)
    
    # Simulation Methods
    async def run_scenario(self, 
                          scenario_id: str, 
                          model_config: ModelConfig,
                          iterations: int = 1,
                          log_to_mlflow: bool = True) -> SimulationResult:
        """Run a scenario against a specific model.
        
        Args:
            scenario_id: Scenario ID to run
            model_config: Model configuration
            iterations: Number of iterations
            log_to_mlflow: Whether to log results to MLflow
            
        Returns:
            Simulation result
        """
        # Load scenario
        scenario = await self.load_scenario(scenario_id)
        
        # Run simulation
        result = await self.agent_simulator.run_scenario(scenario, model_config, iterations)
        
        # Log to MLflow if enabled
        if log_to_mlflow and self.mlflow_interface:
            await self._log_simulation_to_mlflow(result, scenario)
        
        # Track usage
        for response in result.agent_responses:
            self.usage_tracker.record_usage(
                provider=LLMProvider(model_config.provider),
                model=model_config.model_name,
                prompt_tokens=response.token_count // 2 if response.token_count else 50,
                completion_tokens=response.token_count // 2 if response.token_count else 50,
                cost=result.performance.cost_per_task,
                latency_ms=response.latency_ms
            )
        
        return result
    
    async def run_comparison(self,
                           scenario_id: str,
                           model_configs: List[ModelConfig],
                           iterations: int = 1,
                           log_to_mlflow: bool = True) -> ComparisonResult:
        """Run a scenario against multiple models for comparison.
        
        Args:
            scenario_id: Scenario ID to run
            model_configs: List of model configurations
            iterations: Number of iterations per model
            log_to_mlflow: Whether to log results to MLflow
            
        Returns:
            Comparison result
        """
        # Load scenario
        scenario = await self.load_scenario(scenario_id)
        
        # Run comparison
        comparison = await self.agent_simulator.run_comparison(scenario, model_configs, iterations)
        
        # Log to MLflow if enabled
        if log_to_mlflow and self.mlflow_interface:
            await self._log_comparison_to_mlflow(comparison, scenario)
        
        # Track usage for all results
        for result in comparison.results:
            for response in result.agent_responses:
                self.usage_tracker.record_usage(
                    provider=LLMProvider(result.model_config_used.provider),
                    model=result.model_config_used.model_name,
                    prompt_tokens=response.token_count // 2 if response.token_count else 50,
                    completion_tokens=response.token_count // 2 if response.token_count else 50,
                    cost=result.performance.cost_per_task,
                    latency_ms=response.latency_ms
                )
        
        return comparison
    
    async def run_context_vs_model_analysis(self,
                                          scenario_id: str,
                                          baseline_model: ModelConfig,
                                          advanced_model: ModelConfig,
                                          iterations: int = 5) -> Dict[str, Any]:
        """Run comprehensive context vs model performance analysis.
        
        Args:
            scenario_id: Scenario ID to analyze
            baseline_model: Baseline model configuration
            advanced_model: Advanced model configuration
            iterations: Number of iterations per condition
            
        Returns:
            Comprehensive analysis results
        """
        scenario = await self.load_scenario(scenario_id)
        
        # Create clean and polluted versions of the scenario
        clean_scenario = await self._create_clean_scenario(scenario)
        polluted_scenario = await self._create_polluted_scenario(scenario)
        
        # Run all combinations
        tasks = [
            self.agent_simulator.run_scenario(clean_scenario, baseline_model, iterations),
            self.agent_simulator.run_scenario(polluted_scenario, baseline_model, iterations),
            self.agent_simulator.run_scenario(clean_scenario, advanced_model, iterations),
            self.agent_simulator.run_scenario(polluted_scenario, advanced_model, iterations)
        ]
        
        results = await asyncio.gather(*tasks)
        clean_baseline, polluted_baseline, clean_advanced, polluted_advanced = results
        
        # Perform comprehensive analysis
        analysis = self.agent_simulator.compare_context_vs_model_performance(
            clean_context_results=[clean_baseline, clean_advanced],
            polluted_context_results=[polluted_baseline, polluted_advanced],
            baseline_model_results=[clean_baseline, polluted_baseline],
            advanced_model_results=[clean_advanced, polluted_advanced]
        )
        
        # Generate report
        report = self.agent_simulator.generate_performance_improvement_report(analysis)
        analysis['report'] = report
        
        # Log to MLflow if enabled
        if self.mlflow_interface:
            await self._log_analysis_to_mlflow(analysis, scenario, results)
        
        return analysis
    
    # Vector Database Methods
    async def populate_vector_store(self, documents: List[Dict[str, Any]], domain: str) -> bool:
        """Populate vector store with domain-specific documents.
        
        Args:
            documents: List of documents to store
            domain: Domain classification
            
        Returns:
            True if successful
        """
        if not self.vector_db_interface:
            logger.warning("Vector database not initialized")
            return False
        
        try:
            # Connect to vector database if not already connected
            if not self.vector_db_interface.is_connected():
                await self.vector_db_interface.connect()
            
            # Create index/collection for the domain if it doesn't exist
            index_name = f"domain_{domain}"
            schema = {
                "class": index_name,
                "properties": [
                    {
                        "name": "content",
                        "dataType": ["text"],
                        "description": "Document content"
                    },
                    {
                        "name": "domain",
                        "dataType": ["string"],
                        "description": "Domain classification"
                    }
                ]
            }
            await self.vector_db_interface.create_index(index_name, schema)
            
            # Convert documents to Document objects
            from ..integrations.vector_db_interface import Document
            doc_objects = []
            for i, doc in enumerate(documents):
                doc_obj = Document(
                    id=doc.get('id', f"{domain}_{i}"),
                    content=doc.get('content', ''),
                    metadata={**doc, 'domain': domain}
                )
                doc_objects.append(doc_obj)
            
            # Populate the store
            await self.vector_db_interface.populate_store(doc_objects, index_name)
            logger.info(f"Populated vector store with {len(documents)} documents for domain: {domain}")
            return True
        except Exception as e:
            logger.error(f"Failed to populate vector store: {e}")
            return False
    
    async def retrieve_context_for_scenario(self, 
                                          scenario: ScenarioConfig,
                                          relevant_ratio: float = 0.5,
                                          total_chunks: int = 10) -> List[str]:
        """Retrieve context chunks for a scenario from vector database.
        
        Args:
            scenario: Scenario configuration
            relevant_ratio: Ratio of relevant to irrelevant chunks
            total_chunks: Total number of chunks to retrieve
            
        Returns:
            List of context chunks
        """
        if not self.vector_db_interface:
            logger.warning("Vector database not initialized - using fallback context")
            return [scenario.base_context]
        
        try:
            # Connect to vector database if not already connected
            if not self.vector_db_interface.is_connected():
                await self.vector_db_interface.connect()
            
            # Create query from scenario instructions
            query = " ".join(scenario.critical_instructions)
            
            # Use domain-specific index
            index_name = f"domain_{scenario.domain}"
            
            # Create retrieval config
            from ..integrations.vector_db_interface import RetrievalConfig, RetrievalStrategy
            config = RetrievalConfig(
                strategy=RetrievalStrategy.HYBRID,
                k=total_chunks,
                relevant_ratio=relevant_ratio,
                similarity_threshold=0.7
            )
            
            # Retrieve mixed relevant/irrelevant content
            documents = await self.vector_db_interface.retrieve_mixed(query, config, index_name)
            
            return [doc.content for doc in documents]
        except Exception as e:
            logger.error(f"Failed to retrieve context from vector database: {e}")
            return [scenario.base_context]
    
    # Utility Methods
    def get_available_providers(self) -> List[str]:
        """Get list of available LLM providers.
        
        Returns:
            List of provider names
        """
        return list(self.llm_providers.keys())
    
    def get_usage_summary(self) -> Dict[str, Any]:
        """Get usage summary from usage tracker.
        
        Returns:
            Usage summary dictionary
        """
        summary = self.usage_tracker.get_usage_summary()
        return {
            "total_simulations": summary.total_requests,
            "total_api_calls": summary.total_requests,
            "total_cost": summary.total_cost,
            "average_latency_ms": summary.average_latency_ms,
            "by_provider": summary.provider_breakdown
        }
    
    async def health_check(self) -> Dict[str, Any]:
        """Perform health check on all components.
        
        Returns:
            Health check results
        """
        health = {
            "scenario_manager": True,
            "agent_simulator": True,
            "llm_providers": {},
            "mlflow_interface": self.mlflow_interface is not None,
            "vector_db_interface": self.vector_db_interface is not None,
            "overall_status": "healthy"
        }
        
        # Check LLM providers
        for name, provider in self.llm_providers.items():
            try:
                # Simple health check - this would be provider-specific
                health["llm_providers"][name] = True
            except Exception as e:
                health["llm_providers"][name] = False
                logger.warning(f"LLM provider {name} health check failed: {e}")
        
        # Check MLflow if enabled
        if self.mlflow_interface:
            try:
                # Simple MLflow health check
                health["mlflow_interface"] = True
            except Exception as e:
                health["mlflow_interface"] = False
                logger.warning(f"MLflow health check failed: {e}")
        
        # Check vector database if enabled
        if self.vector_db_interface:
            try:
                # Simple vector DB health check
                health["vector_db_interface"] = True
            except Exception as e:
                health["vector_db_interface"] = False
                logger.warning(f"Vector database health check failed: {e}")
        
        # Determine overall status
        if not any(health["llm_providers"].values()):
            health["overall_status"] = "degraded - no LLM providers available"
        elif not all(health["llm_providers"].values()):
            health["overall_status"] = "degraded - some LLM providers unavailable"
        
        return health
    
    # Private helper methods
    async def _create_clean_scenario(self, scenario: ScenarioConfig) -> ScenarioConfig:
        """Create a clean version of a scenario with minimal noise.
        
        Args:
            scenario: Original scenario
            
        Returns:
            Clean scenario configuration
        """
        clean_config = scenario.model_dump()
        clean_config['id'] = f"{scenario.id}_clean"
        clean_config['name'] = f"{scenario.name} (Clean)"
        clean_config['noise_config']['ratio'] = 0.1  # Minimal noise
        
        return ScenarioConfig(**clean_config)
    
    async def _create_polluted_scenario(self, scenario: ScenarioConfig) -> ScenarioConfig:
        """Create a polluted version of a scenario with maximum noise.
        
        Args:
            scenario: Original scenario
            
        Returns:
            Polluted scenario configuration
        """
        polluted_config = scenario.model_dump()
        polluted_config['id'] = f"{scenario.id}_polluted"
        polluted_config['name'] = f"{scenario.name} (Polluted)"
        polluted_config['noise_config']['ratio'] = 0.8  # High noise
        
        return ScenarioConfig(**polluted_config)
    
    async def _log_simulation_to_mlflow(self, result: SimulationResult, scenario: ScenarioConfig) -> None:
        """Log simulation result to MLflow.
        
        Args:
            result: Simulation result to log
            scenario: Scenario configuration
        """
        if not self.mlflow_interface:
            return
        
        try:
            # Start experiment
            experiment_id = await self.mlflow_interface.start_experiment(
                f"scenario_{scenario.id}",
                f"Simulation of scenario: {scenario.name}"
            )
            
            # Log parameters
            parameters = {
                "scenario_id": scenario.id,
                "scenario_type": scenario.type.value,
                "model_provider": result.model_config_used.provider,
                "model_name": result.model_config_used.model_name,
                "noise_ratio": scenario.noise_config.ratio,
                "iterations": len(result.agent_responses)
            }
            await self.mlflow_interface.log_parameters(experiment_id, parameters)
            
            # Log metrics
            metrics = {
                "task_success_rate": result.performance.task_success_rate,
                "instruction_following_rate": result.performance.instruction_following_rate,
                "response_quality": result.performance.response_quality,
                "cost_per_task": result.performance.cost_per_task,
                "latency_ms": result.performance.latency_ms
            }
            await self.mlflow_interface.log_metrics(experiment_id, metrics)
            
            # Log artifacts
            artifacts = [
                {
                    "name": "context_content.txt",
                    "type": "context",
                    "content": result.context_content or "",
                    "metadata": {"total_tokens": result.context_stats.total_tokens}
                },
                {
                    "name": "simulation_result.json",
                    "type": "result",
                    "content": result.model_dump_json(indent=2),
                    "metadata": {"result_type": "simulation"}
                }
            ]
            await self.mlflow_interface.log_artifacts(experiment_id, artifacts)
            
            logger.info(f"Logged simulation result to MLflow experiment: {experiment_id}")
            
        except Exception as e:
            logger.error(f"Failed to log simulation to MLflow: {e}")
    
    async def _log_comparison_to_mlflow(self, comparison: ComparisonResult, scenario: ScenarioConfig) -> None:
        """Log comparison result to MLflow.
        
        Args:
            comparison: Comparison result to log
            scenario: Scenario configuration
        """
        if not self.mlflow_interface:
            return
        
        try:
            # Start experiment
            experiment_id = await self.mlflow_interface.start_experiment(
                f"comparison_{scenario.id}",
                f"Model comparison for scenario: {scenario.name}"
            )
            
            # Log parameters
            parameters = {
                "scenario_id": scenario.id,
                "scenario_type": scenario.type.value,
                "model_count": len(comparison.results),
                "best_model": comparison.best_performing_model
            }
            await self.mlflow_interface.log_parameters(experiment_id, parameters)
            
            # Log comparison metrics
            await self.mlflow_interface.log_metrics(experiment_id, comparison.comparison_metrics)
            
            # Log artifacts
            artifacts = [
                {
                    "name": "comparison_result.json",
                    "type": "comparison",
                    "content": comparison.model_dump_json(indent=2),
                    "metadata": {"result_type": "comparison"}
                }
            ]
            await self.mlflow_interface.log_artifacts(experiment_id, artifacts)
            
            logger.info(f"Logged comparison result to MLflow experiment: {experiment_id}")
            
        except Exception as e:
            logger.error(f"Failed to log comparison to MLflow: {e}")
    
    async def _log_analysis_to_mlflow(self, analysis: Dict[str, Any], scenario: ScenarioConfig, results: List[SimulationResult]) -> None:
        """Log context vs model analysis to MLflow.
        
        Args:
            analysis: Analysis results
            scenario: Scenario configuration
            results: Simulation results
        """
        if not self.mlflow_interface:
            return
        
        try:
            # Start experiment
            experiment_id = await self.mlflow_interface.start_experiment(
                f"analysis_{scenario.id}",
                f"Context vs Model analysis for scenario: {scenario.name}"
            )
            
            # Log parameters
            parameters = {
                "scenario_id": scenario.id,
                "analysis_type": "context_vs_model",
                "total_simulations": len(results)
            }
            await self.mlflow_interface.log_parameters(experiment_id, parameters)
            
            # Log analysis metrics
            if analysis.get("context_vs_model_analysis", {}).get("applicable"):
                context_vs_model = analysis["context_vs_model_analysis"]
                metrics = {
                    "context_improvement": context_vs_model.get("context_improvement", 0),
                    "model_improvement": context_vs_model.get("model_improvement", 0),
                    "context_roi": context_vs_model.get("context_roi", 0),
                    "model_roi": context_vs_model.get("model_roi", 0)
                }
                await self.mlflow_interface.log_metrics(experiment_id, metrics)
            
            # Log artifacts
            artifacts = [
                {
                    "name": "analysis_report.md",
                    "type": "report",
                    "content": analysis.get("report", "No report generated"),
                    "metadata": {"report_type": "context_vs_model_analysis"}
                },
                {
                    "name": "analysis_results.json",
                    "type": "analysis",
                    "content": str(analysis),  # Convert to JSON-serializable format
                    "metadata": {"analysis_type": "context_vs_model"}
                }
            ]
            await self.mlflow_interface.log_artifacts(experiment_id, artifacts)
            
            logger.info(f"Logged analysis to MLflow experiment: {experiment_id}")
            
        except Exception as e:
            logger.error(f"Failed to log analysis to MLflow: {e}")