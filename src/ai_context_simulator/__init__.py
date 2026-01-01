"""AI Context Failure Simulator.

A research and demonstration tool that proves the thesis:
"AI agents fail on bad context, not bad models."
"""

__version__ = "0.1.0"
__author__ = "AI Context Research Team"

# Core imports for public API
from .core.scenario_manager import ScenarioManager
from .core.agent_simulator import AgentSimulator
from .core.integration import AIContextFailureSimulator
from .core.models import ScenarioConfig, SimulationResult, PerformanceMetrics

__all__ = [
    "ScenarioManager",
    "AgentSimulator", 
    "AIContextFailureSimulator",
    "ScenarioConfig",
    "SimulationResult",
    "PerformanceMetrics",
]