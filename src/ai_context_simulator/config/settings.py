"""Application settings and configuration management."""

import os
import yaml
from pathlib import Path
from typing import Optional, List, Dict, Any, Union
from pydantic import BaseModel, Field, field_validator
from functools import lru_cache
import logging

logger = logging.getLogger(__name__)


class LoggingSettings(BaseModel):
    """Logging configuration settings."""
    level: str = "INFO"
    format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    file_path: Optional[str] = None
    max_file_size: int = 10 * 1024 * 1024  # 10MB
    backup_count: int = 5


class ExperimentSettings(BaseModel):
    """Experiment and simulation settings."""
    default_iterations: int = Field(default=100, ge=1, le=10000)
    max_context_length: int = Field(default=32000, ge=1000, le=200000)
    default_noise_ratio: float = Field(default=0.5, ge=0.0, le=1.0)
    timeout_seconds: int = Field(default=300, ge=30, le=3600)
    retry_attempts: int = Field(default=3, ge=1, le=10)
    batch_size: int = Field(default=10, ge=1, le=100)
    
    @field_validator('default_noise_ratio')
    @classmethod
    def validate_noise_ratio(cls, v):
        if not 0.0 <= v <= 1.0:
            raise ValueError('Noise ratio must be between 0.0 and 1.0')
        return v


class WebSettings(BaseModel):
    """Web interface settings."""
    host: str = Field(default="0.0.0.0")
    port: int = Field(default=8080, ge=1024, le=65535)
    debug: bool = Field(default=False)
    cors_origins: List[str] = Field(default_factory=lambda: ["*"])
    max_request_size: int = Field(default=16 * 1024 * 1024)  # 16MB
    
    @field_validator('port')
    @classmethod
    def validate_port(cls, v):
        if not 1024 <= v <= 65535:
            raise ValueError('Port must be between 1024 and 65535')
        return v


class StorageSettings(BaseModel):
    """Data storage settings."""
    scenarios_dir: str = "scenarios"
    results_dir: str = "results"
    logs_dir: str = "logs"
    cache_dir: str = "cache"


class Settings(BaseModel):
    """Main application settings."""
    
    # Environment
    environment: str = Field(default="development")
    debug: bool = Field(default=False)
    
    # Paths
    project_root: Path = Field(default_factory=lambda: Path.cwd())
    data_dir: Path = Field(default_factory=lambda: Path.cwd() / "data")
    
    # Component settings
    logging: LoggingSettings = Field(default_factory=LoggingSettings)
    experiments: ExperimentSettings = Field(default_factory=ExperimentSettings)
    web: WebSettings = Field(default_factory=WebSettings)
    storage: StorageSettings = Field(default_factory=StorageSettings)
    
    # Credentials
    credentials_path: Optional[str] = None
    
    model_config = {
        "env_prefix": "AI_CONTEXT_",
        "case_sensitive": False
    }
        
    def __init__(self, **kwargs):
        """Initialize settings with environment variable overrides."""
        super().__init__(**kwargs)
        self._apply_env_overrides()
        self._ensure_directories()
    
    def _apply_env_overrides(self):
        """Apply environment variable overrides."""
        # Environment
        if env_val := os.getenv("AI_CONTEXT_ENVIRONMENT"):
            self.environment = env_val
            
        if env_val := os.getenv("AI_CONTEXT_DEBUG"):
            self.debug = env_val.lower() in ("true", "1", "yes")
            
        # Logging
        if env_val := os.getenv("AI_CONTEXT_LOG_LEVEL"):
            self.logging.level = env_val
            
        if env_val := os.getenv("AI_CONTEXT_LOG_FILE"):
            self.logging.file_path = env_val
            
        # Web
        if env_val := os.getenv("AI_CONTEXT_WEB_HOST"):
            self.web.host = env_val
            
        if env_val := os.getenv("AI_CONTEXT_WEB_PORT"):
            try:
                self.web.port = int(env_val)
            except ValueError:
                logger.warning(f"Invalid port value: {env_val}")
                
        # Experiments
        if env_val := os.getenv("AI_CONTEXT_MAX_CONTEXT_LENGTH"):
            try:
                self.experiments.max_context_length = int(env_val)
            except ValueError:
                logger.warning(f"Invalid max_context_length value: {env_val}")
                
        if env_val := os.getenv("AI_CONTEXT_TIMEOUT_SECONDS"):
            try:
                self.experiments.timeout_seconds = int(env_val)
            except ValueError:
                logger.warning(f"Invalid timeout_seconds value: {env_val}")
                
        if env_val := os.getenv("AI_CONTEXT_DEFAULT_NOISE_RATIO"):
            try:
                self.experiments.default_noise_ratio = float(env_val)
            except ValueError:
                logger.warning(f"Invalid default_noise_ratio value: {env_val}")
    
    def _ensure_directories(self):
        """Ensure required directories exist."""
        directories = [
            self.data_dir,
            self.data_dir / self.storage.scenarios_dir,
            self.data_dir / self.storage.results_dir,
            self.data_dir / self.storage.logs_dir,
            self.data_dir / self.storage.cache_dir,
        ]
        
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)
    
    def update_settings(self, updates: Dict[str, Any]) -> 'Settings':
        """Update settings with new values and return new instance."""
        current_data = self.model_dump()
        
        # Apply nested updates
        for key, value in updates.items():
            if '.' in key:
                # Handle nested keys like 'web.port' or 'experiments.timeout_seconds'
                parts = key.split('.')
                current = current_data
                for part in parts[:-1]:
                    if part not in current:
                        current[part] = {}
                    current = current[part]
                current[parts[-1]] = value
            else:
                current_data[key] = value
        
        # Create new instance with updated data
        return Settings(**current_data)
    
    def validate_all_settings(self) -> Dict[str, List[str]]:
        """Validate all settings and return any validation errors."""
        errors = {}
        
        # Validate experiment settings
        exp_errors = []
        if not 1 <= self.experiments.default_iterations <= 10000:
            exp_errors.append("default_iterations must be between 1 and 10000")
        if not 1000 <= self.experiments.max_context_length <= 200000:
            exp_errors.append("max_context_length must be between 1000 and 200000")
        if not 0.0 <= self.experiments.default_noise_ratio <= 1.0:
            exp_errors.append("default_noise_ratio must be between 0.0 and 1.0")
        if not 30 <= self.experiments.timeout_seconds <= 3600:
            exp_errors.append("timeout_seconds must be between 30 and 3600")
        if exp_errors:
            errors['experiments'] = exp_errors
        
        # Validate web settings
        web_errors = []
        if not 1024 <= self.web.port <= 65535:
            web_errors.append("port must be between 1024 and 65535")
        if web_errors:
            errors['web'] = web_errors
        
        # Validate paths
        path_errors = []
        if not self.project_root.exists():
            path_errors.append(f"project_root does not exist: {self.project_root}")
        if path_errors:
            errors['paths'] = path_errors
        
        return errors
    
    def save_to_file(self, file_path: Union[str, Path]) -> None:
        """Save current settings to a YAML file."""
        file_path = Path(file_path)
        
        # Convert to dict and handle Path objects
        data = self.model_dump()
        
        # Convert Path objects to strings for YAML serialization
        if 'project_root' in data:
            data['project_root'] = str(data['project_root'])
        if 'data_dir' in data:
            data['data_dir'] = str(data['data_dir'])
        
        with open(file_path, 'w') as f:
            yaml.dump(data, f, default_flow_style=False, sort_keys=False)
        
        logger.info(f"Settings saved to {file_path}")
    
    @classmethod
    def load_from_file(cls, file_path: Union[str, Path]) -> 'Settings':
        """Load settings from a YAML file."""
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"Settings file not found: {file_path}")
        
        with open(file_path, 'r') as f:
            data = yaml.safe_load(f)
        
        # Convert string paths back to Path objects
        if 'project_root' in data and isinstance(data['project_root'], str):
            data['project_root'] = Path(data['project_root'])
        if 'data_dir' in data and isinstance(data['data_dir'], str):
            data['data_dir'] = Path(data['data_dir'])
        
        logger.info(f"Settings loaded from {file_path}")
        return cls(**data)
    
    @property
    def scenarios_path(self) -> Path:
        """Get scenarios directory path."""
        return self.data_dir / self.storage.scenarios_dir
    
    @property
    def results_path(self) -> Path:
        """Get results directory path."""
        return self.data_dir / self.storage.results_dir
    
    @property
    def logs_path(self) -> Path:
        """Get logs directory path."""
        return self.data_dir / self.storage.logs_dir
    
    @property
    def cache_path(self) -> Path:
        """Get cache directory path."""
        return self.data_dir / self.storage.cache_dir


@lru_cache()
def get_settings() -> Settings:
    """Get cached application settings."""
    return Settings()


class ConfigurationManager:
    """Manages application configuration including settings and credentials."""
    
    def __init__(self, settings_path: Optional[str] = None, credentials_path: Optional[str] = None):
        """Initialize configuration manager.
        
        Args:
            settings_path: Path to settings file. If None, uses defaults.
            credentials_path: Path to credentials file. If None, searches standard locations.
        """
        self.settings_path = Path(settings_path) if settings_path else None
        self.credentials_path = credentials_path
        self._settings: Optional[Settings] = None
        self._credentials_manager: Optional['CredentialsManager'] = None
    
    def load_configuration(self) -> Settings:
        """Load complete configuration (settings + credentials validation)."""
        # Load settings
        if self.settings_path and self.settings_path.exists():
            self._settings = Settings.load_from_file(self.settings_path)
        else:
            self._settings = Settings()
        
        # Initialize credentials manager
        from .credentials import CredentialsManager
        self._credentials_manager = CredentialsManager(self.credentials_path)
        
        # Validate credentials are accessible
        try:
            validation = self._credentials_manager.validate_credentials()
            missing_creds = [k for k, v in validation.items() if not v and k in ['weaviate', 'google_ai']]
            if missing_creds:
                logger.warning(f"Missing required credentials: {missing_creds}")
        except Exception as e:
            logger.error(f"Failed to validate credentials: {e}")
        
        return self._settings
    
    def update_settings(self, updates: Dict[str, Any], persist: bool = False) -> Settings:
        """Update settings with runtime changes.
        
        Args:
            updates: Dictionary of setting updates (supports nested keys like 'web.port')
            persist: Whether to save changes to file
            
        Returns:
            Updated settings instance
        """
        if not self._settings:
            self.load_configuration()
        
        # Validate updates before applying
        validation_errors = self._validate_setting_updates(updates)
        if validation_errors:
            raise ValueError(f"Invalid setting updates: {validation_errors}")
        
        # Apply updates
        self._settings = self._settings.update_settings(updates)
        
        # Persist if requested
        if persist and self.settings_path:
            self._settings.save_to_file(self.settings_path)
        
        logger.info(f"Settings updated: {updates}")
        return self._settings
    
    def _validate_setting_updates(self, updates: Dict[str, Any]) -> List[str]:
        """Validate setting updates before applying them."""
        errors = []
        
        for key, value in updates.items():
            if key == 'web.port' or (key == 'port' and isinstance(value, int)):
                if not 1024 <= value <= 65535:
                    errors.append(f"Port must be between 1024 and 65535, got {value}")
            elif key == 'experiments.default_noise_ratio' or (key == 'default_noise_ratio' and isinstance(value, (int, float))):
                if not 0.0 <= value <= 1.0:
                    errors.append(f"Noise ratio must be between 0.0 and 1.0, got {value}")
            elif key == 'experiments.max_context_length' or (key == 'max_context_length' and isinstance(value, int)):
                if not 1000 <= value <= 200000:
                    errors.append(f"Max context length must be between 1000 and 200000, got {value}")
            elif key == 'experiments.timeout_seconds' or (key == 'timeout_seconds' and isinstance(value, int)):
                if not 30 <= value <= 3600:
                    errors.append(f"Timeout must be between 30 and 3600 seconds, got {value}")
        
        return errors
    
    def get_settings(self) -> Settings:
        """Get current settings."""
        if not self._settings:
            self.load_configuration()
        return self._settings
    
    def get_credentials_manager(self) -> 'CredentialsManager':
        """Get credentials manager."""
        if not self._credentials_manager:
            self.load_configuration()
        return self._credentials_manager
    
    def validate_complete_configuration(self) -> Dict[str, Any]:
        """Validate both settings and credentials."""
        results = {
            'settings_valid': True,
            'credentials_valid': True,
            'settings_errors': {},
            'credentials_errors': {},
            'warnings': []
        }
        
        # Validate settings
        if not self._settings:
            self.load_configuration()
        
        settings_errors = self._settings.validate_all_settings()
        if settings_errors:
            results['settings_valid'] = False
            results['settings_errors'] = settings_errors
        
        # Validate credentials
        try:
            if self._credentials_manager:
                cred_validation = self._credentials_manager.validate_credentials()
                missing_creds = [k for k, v in cred_validation.items() if not v]
                if missing_creds:
                    results['credentials_errors'] = {'missing': missing_creds}
                    # Only mark as invalid if required credentials are missing
                    required_creds = ['weaviate', 'google_ai']
                    if any(cred in required_creds for cred in missing_creds):
                        results['credentials_valid'] = False
                    else:
                        results['warnings'].append(f"Optional credentials missing: {missing_creds}")
        except Exception as e:
            results['credentials_valid'] = False
            results['credentials_errors'] = {'exception': str(e)}
        
        return results
    
    def export_configuration(self) -> Dict[str, Any]:
        """Export current configuration (settings only, no credentials)."""
        if not self._settings:
            self.load_configuration()
        
        return {
            'settings': self._settings.model_dump(),
            'validation': self.validate_complete_configuration()
        }