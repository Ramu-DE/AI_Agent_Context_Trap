"""Pytest configuration and fixtures."""

import pytest
import tempfile
import shutil
from pathlib import Path
from unittest.mock import Mock

from src.ai_context_simulator.config import Settings
from src.ai_context_simulator.core import ScenarioManager


@pytest.fixture
def temp_dir():
    """Create a temporary directory for tests."""
    temp_path = Path(tempfile.mkdtemp())
    yield temp_path
    shutil.rmtree(temp_path)


@pytest.fixture
def test_settings(temp_dir):
    """Create test settings with temporary directories."""
    return Settings(
        project_root=temp_dir,
        data_dir=temp_dir / "data",
        debug=True
    )


@pytest.fixture
def scenario_manager(test_settings):
    """Create a scenario manager with test settings."""
    return ScenarioManager(scenarios_dir=test_settings.scenarios_path)


@pytest.fixture
def sample_scenario_config():
    """Sample scenario configuration for testing."""
    return {
        'name': 'Test Scenario',
        'description': 'A test scenario for unit testing',
        'type': 'signal_drowning',
        'base_context': 'This is a test context',
        'critical_instructions': ['Follow this instruction'],
        'noise_config': {
            'ratio': 0.5,
            'types': ['logs'],
            'realism': 'medium'
        },
        'success_criteria': {
            'target_accuracy': 0.8,
            'required_instruction_following': True
        },
        'domain': 'test'
    }


@pytest.fixture
def mock_credentials():
    """Mock credentials for testing."""
    mock_creds = Mock()
    mock_creds.weaviate.api_key = "test_weaviate_key"
    mock_creds.google_ai.api_key = "test_google_key"
    mock_creds.openai.api_key = "test_openai_key"
    mock_creds.anthropic.api_key = "test_anthropic_key"
    mock_creds.mlflow.tracking_uri = "http://localhost:5000"
    return mock_creds