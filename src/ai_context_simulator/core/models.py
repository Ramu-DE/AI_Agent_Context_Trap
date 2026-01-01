"""Data models for the AI Context Failure Simulator."""

from datetime import datetime
from enum import Enum
from typing import Dict, List, Optional, Any, Union
from pydantic import BaseModel, Field, validator


class ScenarioType(str, Enum):
    """Types of context failure scenarios."""
    SIGNAL_DROWNING = "signal_drowning"
    CONFLICTING_INFORMATION = "conflicting_information"
    PATTERN_POLLUTION = "pattern_pollution"


class NoiseType(str, Enum):
    """Types of noise content that can be generated."""
    LOGS = "logs"
    DOCUMENTATION = "documentation"
    CONVERSATIONS = "conversations"
    CODE = "code"
    DATA = "data"


class RealismLevel(str, Enum):
    """Levels of realism for generated content."""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class NoiseConfig(BaseModel):
    """Configuration for noise generation in scenarios."""
    ratio: float = Field(ge=0.0, le=1.0, description="Percentage of context that should be noise")
    types: List[NoiseType] = Field(default_factory=list, description="Types of noise to generate")
    realism: RealismLevel = Field(default=RealismLevel.MEDIUM, description="Realism level of generated noise")
    
    @validator('ratio')
    def validate_ratio(cls, v):
        if not 0.0 <= v <= 1.0:
            raise ValueError('Noise ratio must be between 0.0 and 1.0')
        return v


class SuccessCriteria(BaseModel):
    """Criteria for measuring scenario success."""
    target_accuracy: float = Field(ge=0.0, le=1.0, description="Target accuracy for success")
    required_instruction_following: bool = Field(default=True, description="Whether instruction following is required")
    max_response_time_ms: Optional[int] = Field(default=None, description="Maximum allowed response time")
    custom_metrics: Dict[str, Any] = Field(default_factory=dict, description="Custom success metrics")


class ScenarioConfig(BaseModel):
    """Configuration for a context failure scenario."""
    id: str = Field(description="Unique identifier for the scenario")
    name: str = Field(description="Human-readable name for the scenario")
    description: str = Field(description="Detailed description of the scenario")
    type: ScenarioType = Field(description="Type of failure scenario")
    base_context: str = Field(description="Base context content")
    critical_instructions: List[str] = Field(description="Critical instructions that should be followed")
    noise_config: NoiseConfig = Field(description="Configuration for noise generation")
    success_criteria: SuccessCriteria = Field(description="Criteria for measuring success")
    domain: str = Field(default="general", description="Domain context for the scenario")
    created_at: datetime = Field(default_factory=datetime.now, description="Creation timestamp")
    updated_at: datetime = Field(default_factory=datetime.now, description="Last update timestamp")
    
    model_config = {"json_encoders": {datetime: lambda v: v.isoformat()}}


class ModelConfig(BaseModel):
    """Configuration for an LLM model."""
    provider: str = Field(description="LLM provider (openai, anthropic, google)")
    model_name: str = Field(description="Specific model name")
    temperature: float = Field(default=0.7, ge=0.0, le=2.0, description="Sampling temperature")
    max_tokens: Optional[int] = Field(default=None, description="Maximum tokens to generate")
    top_p: Optional[float] = Field(default=None, ge=0.0, le=1.0, description="Top-p sampling parameter")
    frequency_penalty: Optional[float] = Field(default=None, description="Frequency penalty")
    presence_penalty: Optional[float] = Field(default=None, description="Presence penalty")
    custom_params: Dict[str, Any] = Field(default_factory=dict, description="Provider-specific parameters")


class ContextStats(BaseModel):
    """Statistics about generated context."""
    total_tokens: int = Field(description="Total number of tokens in context")
    signal_tokens: int = Field(description="Number of tokens in signal content")
    noise_tokens: int = Field(description="Number of tokens in noise content")
    signal_ratio: float = Field(description="Ratio of signal to total tokens")
    conflict_count: int = Field(default=0, description="Number of conflicting instructions")
    instruction_positions: List[int] = Field(default_factory=list, description="Positions of critical instructions")


class AgentResponse(BaseModel):
    """Response from an AI agent."""
    content: str = Field(description="Response content")
    timestamp: datetime = Field(default_factory=datetime.now, description="Response timestamp")
    model_config_used: ModelConfig = Field(description="Model configuration used")
    latency_ms: int = Field(description="Response latency in milliseconds")
    token_count: Optional[int] = Field(default=None, description="Number of tokens in response")
    finish_reason: Optional[str] = Field(default=None, description="Reason for completion")
    
    model_config = {"json_encoders": {datetime: lambda v: v.isoformat()}}


class FailureAnalysis(BaseModel):
    """Analysis of failure patterns in agent responses."""
    instruction_followed: Dict[str, bool] = Field(default_factory=dict, description="Which instructions were followed")
    conflicts_resolved: Dict[str, str] = Field(default_factory=dict, description="How conflicts were resolved")
    pattern_matching_appropriate: bool = Field(default=True, description="Whether pattern matching was appropriate")
    failure_categories: List[str] = Field(default_factory=list, description="Categories of failures observed")
    confidence_score: float = Field(default=0.0, ge=0.0, le=1.0, description="Confidence in the analysis")


class PerformanceMetrics(BaseModel):
    """Performance metrics for scenario execution."""
    task_success_rate: float = Field(ge=0.0, le=1.0, description="Overall task success rate")
    instruction_following_rate: float = Field(ge=0.0, le=1.0, description="Rate of instruction following")
    conflict_resolution_accuracy: float = Field(ge=0.0, le=1.0, description="Accuracy of conflict resolution")
    pattern_matching_appropriate: bool = Field(description="Whether pattern matching was appropriate")
    response_quality: float = Field(ge=1.0, le=10.0, description="Response quality score (1-10)")
    context_utilization: float = Field(ge=0.0, le=1.0, description="How much of context was utilized")
    cost_per_task: float = Field(ge=0.0, description="Cost per task execution")
    latency_ms: int = Field(ge=0, description="Average latency in milliseconds")
    
    # Additional metrics
    total_runs: int = Field(default=1, description="Total number of runs")
    successful_runs: int = Field(default=0, description="Number of successful runs")
    failed_runs: int = Field(default=0, description="Number of failed runs")
    
    @validator('response_quality')
    def validate_response_quality(cls, v):
        if not 1.0 <= v <= 10.0:
            raise ValueError('Response quality must be between 1.0 and 10.0')
        return v


class SimulationResult(BaseModel):
    """Result of a scenario simulation."""
    scenario_id: str = Field(description="ID of the scenario that was run")
    model_config_used: ModelConfig = Field(description="Model configuration used")
    timestamp: datetime = Field(default_factory=datetime.now, description="Execution timestamp")
    context_stats: ContextStats = Field(description="Statistics about the generated context")
    performance: PerformanceMetrics = Field(description="Performance metrics")
    agent_responses: List[AgentResponse] = Field(description="All agent responses")
    failure_analysis: FailureAnalysis = Field(description="Analysis of failures")
    mlflow_experiment_id: Optional[str] = Field(default=None, description="MLflow experiment ID")
    mlflow_run_id: Optional[str] = Field(default=None, description="MLflow run ID")
    
    # Additional metadata
    execution_time_ms: int = Field(default=0, description="Total execution time")
    context_content: Optional[str] = Field(default=None, description="Generated context content")
    
    model_config = {"json_encoders": {datetime: lambda v: v.isoformat()}}


class ComparisonResult(BaseModel):
    """Result of comparing multiple simulation runs."""
    scenario_id: str = Field(description="ID of the scenario being compared")
    results: List[SimulationResult] = Field(description="Individual simulation results")
    comparison_metrics: Dict[str, Any] = Field(description="Comparison metrics between runs")
    best_performing_model: str = Field(description="Best performing model configuration")
    performance_improvements: Dict[str, float] = Field(description="Performance improvements between configurations")
    statistical_significance: Dict[str, bool] = Field(default_factory=dict, description="Statistical significance of differences")
    timestamp: datetime = Field(default_factory=datetime.now, description="Comparison timestamp")
    
    model_config = {"json_encoders": {datetime: lambda v: v.isoformat()}}