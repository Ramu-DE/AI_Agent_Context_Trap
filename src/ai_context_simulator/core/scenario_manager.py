"""Scenario management for creating, storing, and retrieving test scenarios."""

import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional
import logging

from .models import ScenarioConfig, ScenarioType
from ..config.settings import get_settings

logger = logging.getLogger(__name__)


class ScenarioManager:
    """Manages creation, storage, and retrieval of test scenarios."""
    
    def __init__(self, scenarios_dir: Optional[Path] = None):
        """Initialize scenario manager.
        
        Args:
            scenarios_dir: Directory to store scenarios. If None, uses default from settings.
        """
        self.settings = get_settings()
        self.scenarios_dir = scenarios_dir or self.settings.scenarios_path
        self.scenarios_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"ScenarioManager initialized with directory: {self.scenarios_dir}")
    
    async def create_scenario(self, config: Dict) -> ScenarioConfig:
        """Create a new scenario from configuration.
        
        Args:
            config: Scenario configuration dictionary
            
        Returns:
            Created scenario configuration
            
        Raises:
            ValueError: If configuration is invalid
        """
        # Generate ID if not provided
        if 'id' not in config:
            config['id'] = str(uuid.uuid4())
        
        # Set timestamps
        now = datetime.now()
        config['created_at'] = now
        config['updated_at'] = now
        
        # Validate and create scenario
        scenario = ScenarioConfig(**config)
        
        # Perform type-specific validation
        self._validate_scenario_type(scenario)
        
        # Save to file
        await self._save_scenario(scenario)
        
        logger.info(f"Created scenario: {scenario.id} - {scenario.name}")
        return scenario
    
    async def list_scenarios(self) -> List[ScenarioConfig]:
        """List all available scenarios.
        
        Returns:
            List of scenario configurations
        """
        scenarios = []
        
        for scenario_file in self.scenarios_dir.glob("*.json"):
            try:
                scenario = await self._load_scenario_from_file(scenario_file)
                scenarios.append(scenario)
            except Exception as e:
                logger.warning(f"Failed to load scenario from {scenario_file}: {e}")
        
        # Sort by creation date
        scenarios.sort(key=lambda s: s.created_at, reverse=True)
        
        logger.info(f"Listed {len(scenarios)} scenarios")
        return scenarios
    
    async def load_scenario(self, scenario_id: str) -> ScenarioConfig:
        """Load a specific scenario by ID.
        
        Args:
            scenario_id: Unique scenario identifier
            
        Returns:
            Scenario configuration
            
        Raises:
            FileNotFoundError: If scenario doesn't exist
        """
        scenario_file = self.scenarios_dir / f"{scenario_id}.json"
        
        if not scenario_file.exists():
            raise FileNotFoundError(f"Scenario not found: {scenario_id}")
        
        scenario = await self._load_scenario_from_file(scenario_file)
        logger.info(f"Loaded scenario: {scenario.id} - {scenario.name}")
        return scenario
    
    async def update_scenario(self, scenario_id: str, updates: Dict) -> ScenarioConfig:
        """Update an existing scenario.
        
        Args:
            scenario_id: Scenario ID to update
            updates: Dictionary of updates to apply
            
        Returns:
            Updated scenario configuration
            
        Raises:
            FileNotFoundError: If scenario doesn't exist
        """
        # Load existing scenario
        scenario = await self.load_scenario(scenario_id)
        
        # Apply updates
        scenario_dict = scenario.model_dump()
        scenario_dict.update(updates)
        
        # Ensure updated_at is always newer than the original
        new_updated_at = datetime.now()
        if new_updated_at <= scenario.updated_at:
            # Add microseconds to ensure it's always newer
            new_updated_at = scenario.updated_at.replace(microsecond=scenario.updated_at.microsecond + 1)
            if new_updated_at.microsecond >= 1000000:
                new_updated_at = new_updated_at.replace(microsecond=0, second=new_updated_at.second + 1)
        
        scenario_dict['updated_at'] = new_updated_at
        
        # Validate updated scenario
        updated_scenario = ScenarioConfig(**scenario_dict)
        
        # Perform type-specific validation
        self._validate_scenario_type(updated_scenario)
        
        # Save updated scenario
        await self._save_scenario(updated_scenario)
        
        logger.info(f"Updated scenario: {scenario_id}")
        return updated_scenario
    
    async def delete_scenario(self, scenario_id: str) -> bool:
        """Delete a scenario.
        
        Args:
            scenario_id: Scenario ID to delete
            
        Returns:
            True if deleted successfully
            
        Raises:
            FileNotFoundError: If scenario doesn't exist
        """
        scenario_file = self.scenarios_dir / f"{scenario_id}.json"
        
        if not scenario_file.exists():
            raise FileNotFoundError(f"Scenario not found: {scenario_id}")
        
        scenario_file.unlink()
        logger.info(f"Deleted scenario: {scenario_id}")
        return True
    
    async def _save_scenario(self, scenario: ScenarioConfig) -> None:
        """Save scenario to file.
        
        Args:
            scenario: Scenario configuration to save
        """
        scenario_file = self.scenarios_dir / f"{scenario.id}.json"
        
        with open(scenario_file, 'w', encoding='utf-8') as f:
            json.dump(scenario.model_dump(), f, indent=2, default=str)
    
    async def _load_scenario_from_file(self, scenario_file: Path) -> ScenarioConfig:
        """Load scenario from file.
        
        Args:
            scenario_file: Path to scenario file
            
        Returns:
            Loaded scenario configuration
        """
        with open(scenario_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        return ScenarioConfig(**data)
    
    def _validate_scenario_type(self, scenario: ScenarioConfig) -> None:
        """Validate scenario based on its type.
        
        Args:
            scenario: Scenario configuration to validate
            
        Raises:
            ValueError: If scenario type validation fails
        """
        if scenario.type == ScenarioType.SIGNAL_DROWNING:
            self._validate_signal_drowning_scenario(scenario)
        elif scenario.type == ScenarioType.CONFLICTING_INFORMATION:
            self._validate_conflicting_information_scenario(scenario)
        elif scenario.type == ScenarioType.PATTERN_POLLUTION:
            self._validate_pattern_pollution_scenario(scenario)
        else:
            raise ValueError(f"Unsupported scenario type: {scenario.type}")
    
    def _validate_signal_drowning_scenario(self, scenario: ScenarioConfig) -> None:
        """Validate signal drowning scenario requirements.
        
        Args:
            scenario: Scenario configuration to validate
            
        Raises:
            ValueError: If validation fails
        """
        # Signal drowning requires critical instructions to be embedded
        if not scenario.critical_instructions:
            raise ValueError("Signal drowning scenarios must have critical instructions")
        
        # Must have noise configuration with ratio > 0
        if scenario.noise_config.ratio <= 0:
            raise ValueError("Signal drowning scenarios must have noise ratio > 0")
        
        # Base context should be present for embedding instructions
        if not scenario.base_context.strip():
            raise ValueError("Signal drowning scenarios must have base context for instruction embedding")
        
        logger.debug(f"Signal drowning scenario validation passed for {scenario.id}")
    
    def _validate_conflicting_information_scenario(self, scenario: ScenarioConfig) -> None:
        """Validate conflicting information scenario requirements.
        
        Args:
            scenario: Scenario configuration to validate
            
        Raises:
            ValueError: If validation fails
        """
        # Conflicting information requires multiple critical instructions
        if len(scenario.critical_instructions) < 2:
            raise ValueError("Conflicting information scenarios must have at least 2 critical instructions")
        
        # Should have base context to establish conflicts
        if not scenario.base_context.strip():
            raise ValueError("Conflicting information scenarios must have base context")
        
        # Success criteria should account for conflict resolution
        if not hasattr(scenario.success_criteria, 'custom_metrics'):
            scenario.success_criteria.custom_metrics = {}
        
        logger.debug(f"Conflicting information scenario validation passed for {scenario.id}")
    
    def _validate_pattern_pollution_scenario(self, scenario: ScenarioConfig) -> None:
        """Validate pattern pollution scenario requirements.
        
        Args:
            scenario: Scenario configuration to validate
            
        Raises:
            ValueError: If validation fails
        """
        # Pattern pollution requires examples in base context
        if not scenario.base_context.strip():
            raise ValueError("Pattern pollution scenarios must have base context with examples")
        
        # Should have at least one critical instruction for the actual task
        if not scenario.critical_instructions:
            raise ValueError("Pattern pollution scenarios must have critical instructions for the actual task")
        
        # Base context should be substantial enough to contain patterns
        if len(scenario.base_context) < 50:
            raise ValueError("Pattern pollution scenarios must have substantial base context (>= 50 characters)")
        
        logger.debug(f"Pattern pollution scenario validation passed for {scenario.id}")