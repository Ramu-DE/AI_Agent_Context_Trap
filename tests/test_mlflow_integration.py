"""Property-based tests for MLflow integration."""

import pytest
from hypothesis import given, strategies as st, settings
from unittest.mock import Mock, patch, MagicMock
import json
import tempfile
from pathlib import Path
from datetime import datetime

from src.ai_context_simulator.integrations.mlflow_interface import MLflowInterface


# Test data generators
@st.composite
def experiment_parameters_strategy(draw):
    """Generate valid experiment parameters."""
    return {
        draw(st.text(min_size=1, max_size=20, alphabet=st.characters(whitelist_categories=('Lu', 'Ll', 'Nd')))): 
        draw(st.one_of(
            st.text(max_size=100),
            st.integers(),
            st.floats(allow_nan=False, allow_infinity=False),
            st.booleans()
        ))
        for _ in range(draw(st.integers(min_value=1, max_value=10)))
    }


@st.composite
def experiment_metrics_strategy(draw):
    """Generate valid experiment metrics."""
    return {
        draw(st.text(min_size=1, max_size=20, alphabet=st.characters(whitelist_categories=('Lu', 'Ll', 'Nd')))): 
        draw(st.floats(min_value=0.0, max_value=1000.0, allow_nan=False, allow_infinity=False))
        for _ in range(draw(st.integers(min_value=1, max_value=10)))
    }


@st.composite
def simulation_result_strategy(draw):
    """Generate valid simulation results."""
    return {
        'scenario_id': draw(st.text(min_size=1, max_size=50)),
        'model': draw(st.sampled_from(['gpt-4', 'claude-3-sonnet', 'gemini-pro'])),
        'timestamp': datetime.now().isoformat(),
        'performance': {
            'success_rate': draw(st.floats(min_value=0.0, max_value=1.0)),
            'latency_ms': draw(st.integers(min_value=1, max_value=5000)),
            'cost': draw(st.floats(min_value=0.0, max_value=10.0))
        },
        'scenario_config': {
            'type': draw(st.sampled_from(['signal_drowning', 'conflicting_information', 'pattern_pollution'])),
            'noise_ratio': draw(st.floats(min_value=0.0, max_value=1.0))
        }
    }


class TestMLflowIntegrationProperties:
    """Property-based tests for MLflow integration."""
    
    @given(experiment_parameters_strategy())
    @settings(max_examples=30, deadline=None)
    def test_property_25_mlflow_experiment_logging_completeness(self, parameters):
        """
        Feature: ai-context-failure-simulator, Property 25: MLflow Experiment Logging Completeness
        For any simulation run, all experiment parameters, metrics, and artifacts should be logged to MLflow
        **Validates: Requirements 8.1, 8.2**
        """
        with patch('src.ai_context_simulator.integrations.mlflow_interface.mlflow') as mock_mlflow:
            # Mock MLflow functions
            mock_mlflow.set_tracking_uri = Mock()
            mock_mlflow.get_experiment_by_name = Mock(return_value=None)
            mock_mlflow.create_experiment = Mock(return_value="test-experiment-id")
            mock_mlflow.start_run = Mock()
            mock_mlflow.end_run = Mock()
            mock_mlflow.log_params = Mock()
            mock_mlflow.log_metrics = Mock()
            mock_mlflow.log_artifact = Mock()
            
            # Mock run object
            mock_run = Mock()
            mock_run.info.run_id = "test-run-id"
            mock_mlflow.start_run.return_value = mock_run
            
            # Create MLflow interface
            interface = MLflowInterface(
                tracking_uri="http://localhost:5000",
                experiment_name="test-experiment"
            )
            
            # Start experiment and log parameters
            run_id = interface.start_experiment()
            interface.log_parameters(parameters)
            
            # Verify all parameters were logged
            mock_mlflow.log_params.assert_called_once()
            logged_params = mock_mlflow.log_params.call_args[0][0]
            
            # All parameters should be present and converted to strings
            for key, value in parameters.items():
                assert key in logged_params
                assert isinstance(logged_params[key], str)
                
            # Verify run was started
            assert run_id == "test-run-id"
            mock_mlflow.start_run.assert_called_once()
    
    @given(experiment_metrics_strategy())
    @settings(max_examples=30, deadline=None)
    def test_property_26_mlflow_experiment_reproducibility(self, metrics):
        """
        Feature: ai-context-failure-simulator, Property 26: MLflow Experiment Reproducibility
        For any logged experiment, retrieving the experiment data should provide sufficient information to reproduce the results
        **Validates: Requirements 8.5**
        """
        with patch('src.ai_context_simulator.integrations.mlflow_interface.mlflow') as mock_mlflow:
            # Mock MLflow functions
            mock_mlflow.set_tracking_uri = Mock()
            mock_mlflow.get_experiment_by_name = Mock(return_value=None)
            mock_mlflow.create_experiment = Mock(return_value="test-experiment-id")
            mock_mlflow.start_run = Mock()
            mock_mlflow.log_metrics = Mock()
            mock_mlflow.search_runs = Mock()
            mock_mlflow.get_run = Mock()
            
            # Mock run object
            mock_run = Mock()
            mock_run.info.run_id = "test-run-id"
            mock_run.info.start_time = 1234567890
            mock_run.info.end_time = 1234567900
            mock_run.info.status = "FINISHED"
            mock_run.data.metrics = metrics
            mock_run.data.params = {"test_param": "test_value"}
            mock_run.data.tags = {"test_tag": "test_value"}
            mock_mlflow.start_run.return_value = mock_run
            mock_mlflow.get_run.return_value = mock_run
            
            # Create MLflow interface
            interface = MLflowInterface(
                tracking_uri="http://localhost:5000",
                experiment_name="test-experiment"
            )
            
            # Start experiment and log metrics
            run_id = interface.start_experiment()
            interface.log_metrics(metrics)
            
            # Retrieve experiment data for reproducibility
            comparison_data = interface.compare_runs([run_id])
            
            # Verify all necessary data is present for reproducibility
            assert 'runs' in comparison_data
            assert len(comparison_data['runs']) == 1
            
            run_data = comparison_data['runs'][0]
            assert run_data['run_id'] == run_id
            assert 'metrics' in run_data
            assert 'params' in run_data
            assert 'tags' in run_data
            assert 'start_time' in run_data
            assert 'end_time' in run_data
            assert 'status' in run_data
            
            # Verify metrics are preserved
            for key, value in metrics.items():
                assert key in run_data['metrics']
    
    @given(simulation_result_strategy())
    @settings(max_examples=30, deadline=None)
    def test_property_28_mlflow_artifact_storage_completeness(self, simulation_result):
        """
        Feature: ai-context-failure-simulator, Property 28: MLflow Artifact Storage Completeness
        For any experiment run, all generated artifacts (contexts, responses, reports) should be stored and retrievable from MLflow
        **Validates: Requirements 8.4**
        """
        with patch('src.ai_context_simulator.integrations.mlflow_interface.mlflow') as mock_mlflow, \
             patch('tempfile.NamedTemporaryFile') as mock_temp_file, \
             patch('os.unlink') as mock_unlink:
            
            # Mock MLflow functions
            mock_mlflow.set_tracking_uri = Mock()
            mock_mlflow.get_experiment_by_name = Mock(return_value=None)
            mock_mlflow.create_experiment = Mock(return_value="test-experiment-id")
            mock_mlflow.start_run = Mock()
            mock_mlflow.log_artifact = Mock()
            mock_mlflow.log_params = Mock()
            mock_mlflow.log_metrics = Mock()
            
            # Mock temporary file
            mock_file = Mock()
            mock_file.name = "/tmp/test_artifact.json"
            mock_temp_file.return_value.__enter__.return_value = mock_file
            
            # Mock run object
            mock_run = Mock()
            mock_run.info.run_id = "test-run-id"
            mock_mlflow.start_run.return_value = mock_run
            
            # Create MLflow interface
            interface = MLflowInterface(
                tracking_uri="http://localhost:5000",
                experiment_name="test-experiment"
            )
            
            # Start experiment and log simulation result
            run_id = interface.start_experiment()
            interface.log_simulation_result(simulation_result, "test_simulation")
            
            # Verify artifacts were logged
            # Should log JSON artifact for the simulation result
            mock_mlflow.log_artifact.assert_called()
            
            # Verify parameters were logged from scenario config
            mock_mlflow.log_params.assert_called()
            logged_params = mock_mlflow.log_params.call_args[0][0]
            
            # Should include scenario parameters
            assert any(key.startswith('scenario_') for key in logged_params.keys())
            
            # Verify metrics were logged from performance data
            mock_mlflow.log_metrics.assert_called()
            logged_metrics = mock_mlflow.log_metrics.call_args[0][0]
            
            # Should include performance metrics
            assert any(key.startswith('performance_') for key in logged_metrics.keys())
    
    @given(st.text(min_size=1, max_size=1000))
    @settings(max_examples=20, deadline=None)
    def test_text_artifact_logging(self, text_content):
        """Test that text artifacts are properly logged."""
        with patch('src.ai_context_simulator.integrations.mlflow_interface.mlflow') as mock_mlflow, \
             patch('tempfile.NamedTemporaryFile') as mock_temp_file, \
             patch('os.unlink') as mock_unlink:
            
            # Mock MLflow functions
            mock_mlflow.set_tracking_uri = Mock()
            mock_mlflow.get_experiment_by_name = Mock(return_value=None)
            mock_mlflow.create_experiment = Mock(return_value="test-experiment-id")
            mock_mlflow.log_artifact = Mock()
            
            # Mock temporary file
            mock_file = Mock()
            mock_file.name = "/tmp/test_text.txt"
            mock_temp_file.return_value.__enter__.return_value = mock_file
            
            # Create MLflow interface
            interface = MLflowInterface(
                tracking_uri="http://localhost:5000",
                experiment_name="test-experiment"
            )
            
            # Log text artifact
            interface.log_text_artifact(text_content, "test_artifact.txt")
            
            # Verify text was written to temporary file
            mock_file.write.assert_called_once_with(text_content)
            
            # Verify artifact was logged
            mock_mlflow.log_artifact.assert_called_once_with(mock_file.name, None)
            
            # Verify temporary file was cleaned up
            mock_unlink.assert_called_once_with(mock_file.name)
    
    @given(st.dictionaries(
        st.text(min_size=1, max_size=20), 
        st.one_of(st.text(), st.integers(), st.floats(allow_nan=False), st.booleans()),
        min_size=1, max_size=10
    ))
    @settings(max_examples=20, deadline=None)
    def test_json_artifact_logging(self, json_data):
        """Test that JSON artifacts are properly logged."""
        with patch('src.ai_context_simulator.integrations.mlflow_interface.mlflow') as mock_mlflow, \
             patch('tempfile.NamedTemporaryFile') as mock_temp_file, \
             patch('os.unlink') as mock_unlink:
            
            # Mock MLflow functions
            mock_mlflow.set_tracking_uri = Mock()
            mock_mlflow.get_experiment_by_name = Mock(return_value=None)
            mock_mlflow.create_experiment = Mock(return_value="test-experiment-id")
            mock_mlflow.log_artifact = Mock()
            
            # Mock temporary file
            mock_file = Mock()
            mock_file.name = "/tmp/test_data.json"
            mock_temp_file.return_value.__enter__.return_value = mock_file
            
            # Create MLflow interface
            interface = MLflowInterface(
                tracking_uri="http://localhost:5000",
                experiment_name="test-experiment"
            )
            
            # Log JSON artifact
            interface.log_json_artifact(json_data, "test_data")
            
            # Verify JSON was written to temporary file
            mock_file.write.assert_called_once()
            written_content = mock_file.write.call_args[0][0]
            
            # Verify it's valid JSON
            parsed_data = json.loads(written_content)
            assert parsed_data == json_data
            
            # Verify artifact was logged with .json extension
            mock_mlflow.log_artifact.assert_called_once_with(mock_file.name, None)
    
    def test_experiment_creation_and_retrieval(self):
        """Test experiment creation and retrieval functionality."""
        with patch('src.ai_context_simulator.integrations.mlflow_interface.mlflow') as mock_mlflow:
            # Mock MLflow functions
            mock_mlflow.set_tracking_uri = Mock()
            mock_mlflow.get_experiment_by_name = Mock(return_value=None)
            mock_mlflow.create_experiment = Mock(return_value="new-experiment-id")
            
            # Create MLflow interface
            interface = MLflowInterface(
                tracking_uri="http://localhost:5000",
                experiment_name="new-test-experiment"
            )
            
            # Verify experiment was created
            mock_mlflow.create_experiment.assert_called_once_with(
                name="new-test-experiment",
                artifact_location=None
            )
            assert interface.experiment_id == "new-experiment-id"
            
            # Test with existing experiment
            mock_experiment = Mock()
            mock_experiment.experiment_id = "existing-experiment-id"
            mock_mlflow.get_experiment_by_name.return_value = mock_experiment
            mock_mlflow.create_experiment.reset_mock()
            
            interface2 = MLflowInterface(
                tracking_uri="http://localhost:5000",
                experiment_name="existing-experiment"
            )
            
            # Verify existing experiment was used
            mock_mlflow.create_experiment.assert_not_called()
            assert interface2.experiment_id == "existing-experiment-id"
    
    @given(st.lists(st.text(min_size=1, max_size=20), min_size=1, max_size=5))
    @settings(max_examples=20, deadline=None)
    def test_run_comparison_functionality(self, run_ids):
        """Test run comparison functionality."""
        with patch('src.ai_context_simulator.integrations.mlflow_interface.mlflow') as mock_mlflow:
            # Mock MLflow functions
            mock_mlflow.set_tracking_uri = Mock()
            mock_mlflow.get_experiment_by_name = Mock(return_value=None)
            mock_mlflow.create_experiment = Mock(return_value="test-experiment-id")
            mock_mlflow.get_run = Mock()
            
            # Mock run data for each run ID
            def mock_get_run(run_id):
                mock_run = Mock()
                mock_run.info.run_id = run_id
                mock_run.info.start_time = 1234567890
                mock_run.info.end_time = 1234567900
                mock_run.info.status = "FINISHED"
                mock_run.data.metrics = {"accuracy": 0.95}
                mock_run.data.params = {"model": "test-model"}
                mock_run.data.tags = {"version": "1.0"}
                return mock_run
            
            mock_mlflow.get_run.side_effect = mock_get_run
            
            # Create MLflow interface
            interface = MLflowInterface(
                tracking_uri="http://localhost:5000",
                experiment_name="test-experiment"
            )
            
            # Compare runs
            comparison_result = interface.compare_runs(run_ids)
            
            # Verify comparison structure
            assert 'runs' in comparison_result
            assert 'comparison_time' in comparison_result
            assert len(comparison_result['runs']) == len(run_ids)
            
            # Verify each run is included
            returned_run_ids = [run['run_id'] for run in comparison_result['runs']]
            for run_id in run_ids:
                assert run_id in returned_run_ids
            
            # Verify get_run was called for each run ID
            assert mock_mlflow.get_run.call_count == len(run_ids)