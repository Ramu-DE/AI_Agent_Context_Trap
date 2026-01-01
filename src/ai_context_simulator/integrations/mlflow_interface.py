"""MLflow experiment tracking integration."""

import os
import json
import logging
from typing import Dict, Any, List, Optional, Union
from datetime import datetime
from pathlib import Path
import tempfile

try:
    import mlflow
    import mlflow.tracking
    from mlflow.entities import Experiment, Run
    from mlflow.exceptions import MlflowException
except ImportError:
    mlflow = None
    Experiment = None
    Run = None
    MlflowException = None

logger = logging.getLogger(__name__)


class MLflowInterface:
    """Interface for MLflow experiment tracking."""
    
    def __init__(self, tracking_uri: str, experiment_name: str, artifact_location: Optional[str] = None):
        """Initialize MLflow interface.
        
        Args:
            tracking_uri: MLflow tracking server URI
            experiment_name: Name of the experiment
            artifact_location: Optional custom artifact storage location
        """
        if mlflow is None:
            raise ImportError("MLflow not installed. Run: pip install mlflow")
        
        self.tracking_uri = tracking_uri
        self.experiment_name = experiment_name
        self.artifact_location = artifact_location
        
        # Set tracking URI
        mlflow.set_tracking_uri(tracking_uri)
        
        # Create or get experiment
        self.experiment_id = self._get_or_create_experiment()
        
        logger.info(f"MLflow initialized with experiment: {experiment_name} (ID: {self.experiment_id})")
    
    def _get_or_create_experiment(self) -> str:
        """Get existing experiment or create new one.
        
        Returns:
            Experiment ID
        """
        try:
            experiment = mlflow.get_experiment_by_name(self.experiment_name)
            if experiment:
                return experiment.experiment_id
        except Exception:
            pass
        
        # Create new experiment
        experiment_id = mlflow.create_experiment(
            name=self.experiment_name,
            artifact_location=self.artifact_location
        )
        return experiment_id
    
    def start_experiment(self, run_name: Optional[str] = None, tags: Optional[Dict[str, str]] = None) -> str:
        """Start a new MLflow run.
        
        Args:
            run_name: Optional name for the run
            tags: Optional tags for the run
            
        Returns:
            Run ID
        """
        run = mlflow.start_run(
            experiment_id=self.experiment_id,
            run_name=run_name,
            tags=tags
        )
        
        logger.info(f"Started MLflow run: {run.info.run_id}")
        return run.info.run_id
    
    def end_run(self, status: str = "FINISHED") -> None:
        """End the current MLflow run.
        
        Args:
            status: Run status (FINISHED, FAILED, KILLED)
        """
        mlflow.end_run(status=status)
        logger.info(f"Ended MLflow run with status: {status}")
    
    def log_parameters(self, parameters: Dict[str, Any]) -> None:
        """Log parameters to current run.
        
        Args:
            parameters: Dictionary of parameters to log
        """
        try:
            # Convert complex objects to strings
            processed_params = {}
            for key, value in parameters.items():
                if isinstance(value, (dict, list)):
                    processed_params[key] = json.dumps(value)
                else:
                    processed_params[key] = str(value)
            
            mlflow.log_params(processed_params)
            logger.debug(f"Logged {len(parameters)} parameters")
            
        except Exception as e:
            logger.error(f"Failed to log parameters: {e}")
            raise
    
    def log_metrics(self, metrics: Dict[str, Union[int, float]], step: Optional[int] = None) -> None:
        """Log metrics to current run.
        
        Args:
            metrics: Dictionary of metrics to log
            step: Optional step number for time series metrics
        """
        try:
            mlflow.log_metrics(metrics, step=step)
            logger.debug(f"Logged {len(metrics)} metrics")
            
        except Exception as e:
            logger.error(f"Failed to log metrics: {e}")
            raise
    
    def log_artifact(self, local_path: str, artifact_path: Optional[str] = None) -> None:
        """Log an artifact file.
        
        Args:
            local_path: Path to local file
            artifact_path: Optional path within artifact store
        """
        try:
            mlflow.log_artifact(local_path, artifact_path)
            logger.debug(f"Logged artifact: {local_path}")
            
        except Exception as e:
            logger.error(f"Failed to log artifact: {e}")
            raise
    
    def log_text_artifact(self, text: str, filename: str, artifact_path: Optional[str] = None) -> None:
        """Log text content as an artifact.
        
        Args:
            text: Text content to log
            filename: Name for the artifact file
            artifact_path: Optional path within artifact store
        """
        try:
            # Create temporary file
            with tempfile.NamedTemporaryFile(mode='w', suffix=f'_{filename}', delete=False) as f:
                f.write(text)
                temp_path = f.name
            
            # Log the file
            self.log_artifact(temp_path, artifact_path)
            
            # Clean up
            os.unlink(temp_path)
            
        except Exception as e:
            logger.error(f"Failed to log text artifact: {e}")
            raise
    
    def log_json_artifact(self, data: Dict[str, Any], filename: str, artifact_path: Optional[str] = None) -> None:
        """Log JSON data as an artifact.
        
        Args:
            data: Dictionary to log as JSON
            filename: Name for the artifact file
            artifact_path: Optional path within artifact store
        """
        try:
            json_text = json.dumps(data, indent=2, default=str)
            if not filename.endswith('.json'):
                filename += '.json'
            self.log_text_artifact(json_text, filename, artifact_path)
            
        except Exception as e:
            logger.error(f"Failed to log JSON artifact: {e}")
            raise
    
    def log_simulation_result(self, result: Dict[str, Any], artifact_name: str = "simulation_result") -> None:
        """Log a complete simulation result.
        
        Args:
            result: Simulation result dictionary
            artifact_name: Name for the artifact
        """
        try:
            # Log metrics
            if 'performance' in result:
                performance = result['performance']
                metrics = {}
                
                for key, value in performance.items():
                    if isinstance(value, (int, float)):
                        metrics[f"performance_{key}"] = value
                
                if metrics:
                    self.log_metrics(metrics)
            
            # Log parameters
            if 'scenario_config' in result:
                config = result['scenario_config']
                params = {}
                
                for key, value in config.items():
                    if not isinstance(value, (dict, list)):
                        params[f"scenario_{key}"] = value
                
                if params:
                    self.log_parameters(params)
            
            # Log full result as artifact
            self.log_json_artifact(result, artifact_name)
            
        except Exception as e:
            logger.error(f"Failed to log simulation result: {e}")
            raise
    
    def get_experiment_runs(self, max_results: int = 100) -> List[Dict[str, Any]]:
        """Get runs from the current experiment.
        
        Args:
            max_results: Maximum number of runs to return
            
        Returns:
            List of run information dictionaries
        """
        try:
            runs = mlflow.search_runs(
                experiment_ids=[self.experiment_id],
                max_results=max_results,
                order_by=["start_time DESC"]
            )
            
            return runs.to_dict('records') if not runs.empty else []
            
        except Exception as e:
            logger.error(f"Failed to get experiment runs: {e}")
            return []
    
    def compare_runs(self, run_ids: List[str]) -> Dict[str, Any]:
        """Compare multiple runs.
        
        Args:
            run_ids: List of run IDs to compare
            
        Returns:
            Comparison data
        """
        try:
            runs_data = []
            
            for run_id in run_ids:
                run = mlflow.get_run(run_id)
                run_data = {
                    'run_id': run_id,
                    'metrics': run.data.metrics,
                    'params': run.data.params,
                    'tags': run.data.tags,
                    'start_time': run.info.start_time,
                    'end_time': run.info.end_time,
                    'status': run.info.status
                }
                runs_data.append(run_data)
            
            return {
                'runs': runs_data,
                'comparison_time': datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"Failed to compare runs: {e}")
            return {'error': str(e)}
    
    def export_experiment_data(self, format: str = 'json') -> str:
        """Export experiment data.
        
        Args:
            format: Export format ('json' or 'csv')
            
        Returns:
            Exported data as string
        """
        try:
            runs = mlflow.search_runs(experiment_ids=[self.experiment_id])
            
            if format.lower() == 'csv':
                return runs.to_csv(index=False)
            else:
                return runs.to_json(orient='records', indent=2)
                
        except Exception as e:
            logger.error(f"Failed to export experiment data: {e}")
            return json.dumps({'error': str(e)})
    
    def get_run_artifacts(self, run_id: str) -> List[str]:
        """Get list of artifacts for a run.
        
        Args:
            run_id: Run ID
            
        Returns:
            List of artifact paths
        """
        try:
            client = mlflow.tracking.MlflowClient()
            artifacts = client.list_artifacts(run_id)
            return [artifact.path for artifact in artifacts]
            
        except Exception as e:
            logger.error(f"Failed to get run artifacts: {e}")
            return []
    
    def download_artifact(self, run_id: str, artifact_path: str, dst_path: Optional[str] = None) -> str:
        """Download an artifact from a run.
        
        Args:
            run_id: Run ID
            artifact_path: Path to artifact within the run
            dst_path: Optional destination path
            
        Returns:
            Local path to downloaded artifact
        """
        try:
            client = mlflow.tracking.MlflowClient()
            return client.download_artifacts(run_id, artifact_path, dst_path)
            
        except Exception as e:
            logger.error(f"Failed to download artifact: {e}")
            raise
    
    def set_experiment_tag(self, key: str, value: str) -> None:
        """Set a tag on the experiment.
        
        Args:
            key: Tag key
            value: Tag value
        """
        try:
            client = mlflow.tracking.MlflowClient()
            client.set_experiment_tag(self.experiment_id, key, value)
            
        except Exception as e:
            logger.error(f"Failed to set experiment tag: {e}")
            raise
    
    def delete_run(self, run_id: str) -> None:
        """Delete a run.
        
        Args:
            run_id: Run ID to delete
        """
        try:
            client = mlflow.tracking.MlflowClient()
            client.delete_run(run_id)
            logger.info(f"Deleted run: {run_id}")
            
        except Exception as e:
            logger.error(f"Failed to delete run: {e}")
            raise