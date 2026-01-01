"""MLflow setup and configuration script."""

import os
import mlflow
from pathlib import Path
import logging

from src.ai_context_simulator.config import CredentialsManager, get_settings

logger = logging.getLogger(__name__)


def setup_mlflow():
    """Set up MLflow tracking server and experiment."""
    try:
        # Load configuration
        settings = get_settings()
        creds_manager = CredentialsManager()
        mlflow_config = creds_manager.get_mlflow_config()
        
        # Set MLflow tracking URI
        mlflow.set_tracking_uri(mlflow_config.tracking_uri)
        logger.info(f"MLflow tracking URI set to: {mlflow_config.tracking_uri}")
        
        # Create or get experiment
        try:
            experiment = mlflow.get_experiment_by_name(mlflow_config.experiment_name)
            if experiment is None:
                experiment_id = mlflow.create_experiment(
                    name=mlflow_config.experiment_name,
                    artifact_location=mlflow_config.artifact_location
                )
                logger.info(f"Created MLflow experiment: {mlflow_config.experiment_name} (ID: {experiment_id})")
            else:
                logger.info(f"Using existing MLflow experiment: {mlflow_config.experiment_name}")
        except Exception as e:
            logger.warning(f"Could not create/access MLflow experiment: {e}")
        
        # Test connection
        try:
            experiments = mlflow.search_experiments()
            logger.info(f"MLflow connection successful - found {len(experiments)} experiments")
        except Exception as e:
            logger.error(f"MLflow connection test failed: {e}")
            raise
            
    except Exception as e:
        logger.error(f"MLflow setup failed: {e}")
        raise


def start_local_mlflow_server(host="0.0.0.0", port=5000):
    """Start a local MLflow tracking server."""
    import subprocess
    import sys
    
    try:
        # Create MLflow directory
        mlflow_dir = Path("mlruns")
        mlflow_dir.mkdir(exist_ok=True)
        
        # Start MLflow server
        cmd = [
            sys.executable, "-m", "mlflow", "server",
            "--host", host,
            "--port", str(port),
            "--backend-store-uri", f"file://{mlflow_dir.absolute()}",
            "--default-artifact-root", f"file://{mlflow_dir.absolute()}/artifacts"
        ]
        
        print(f"Starting MLflow server at http://{host}:{port}")
        print("Press Ctrl+C to stop the server")
        
        subprocess.run(cmd)
        
    except KeyboardInterrupt:
        print("\nMLflow server stopped")
    except Exception as e:
        print(f"Failed to start MLflow server: {e}")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "server":
        # Start local server
        start_local_mlflow_server()
    else:
        # Setup MLflow configuration
        setup_mlflow()