"""Credentials management for secure API key handling."""

import os
import yaml
import json
import base64
from pathlib import Path
from typing import Dict, Any, Optional, Union
from pydantic import BaseModel, Field
from cryptography.fernet import Fernet
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
import logging

logger = logging.getLogger(__name__)


class WeaviateConfig(BaseModel):
    """Weaviate vector database configuration."""
    cluster_name: str
    rest_endpoint: str
    grpc_endpoint: str
    api_key_name: str
    api_key: str


class GoogleAIConfig(BaseModel):
    """Google AI/Gemini configuration."""
    key_name: str
    api_key: str
    project_id: str
    service_account_path: Optional[str] = None
    service_account_json: Optional[Dict[str, Any]] = None
    
    def get_credentials(self) -> Union[str, Dict[str, Any]]:
        """Get credentials for Google AI services."""
        if self.service_account_json:
            return self.service_account_json
        elif self.service_account_path and Path(self.service_account_path).exists():
            with open(self.service_account_path, 'r') as f:
                return json.load(f)
        return self.api_key


class MLflowConfig(BaseModel):
    """MLflow experiment tracking configuration."""
    tracking_uri: str = "http://localhost:5000"
    experiment_name: str = "ai-context-failure-experiments"
    artifact_location: Optional[str] = None


class OpenAIConfig(BaseModel):
    """OpenAI API configuration."""
    api_key: str = ""
    organization: Optional[str] = None


class AnthropicConfig(BaseModel):
    """Anthropic API configuration."""
    api_key: str = ""


class CredentialsConfig(BaseModel):
    """Complete credentials configuration."""
    weaviate: WeaviateConfig
    google_ai: GoogleAIConfig
    mlflow: MLflowConfig
    openai: OpenAIConfig = Field(default_factory=OpenAIConfig)
    anthropic: AnthropicConfig = Field(default_factory=AnthropicConfig)


class CredentialsManager:
    """Manages secure loading and access to API credentials."""
    
    def __init__(self, credentials_path: Optional[str] = None, encryption_key: Optional[str] = None):
        """Initialize credentials manager.
        
        Args:
            credentials_path: Path to credentials.yaml file. If None, searches for it.
            encryption_key: Key for encrypting/decrypting credentials. If None, uses environment variable.
        """
        self.credentials_path = self._find_credentials_file(credentials_path)
        self.encryption_key = encryption_key or os.getenv("AI_CONTEXT_ENCRYPTION_KEY")
        self._credentials: Optional[CredentialsConfig] = None
        self._cipher_suite: Optional[Fernet] = None
        
        if self.encryption_key:
            self._setup_encryption()
    
    def _setup_encryption(self):
        """Set up encryption cipher suite."""
        try:
            # If encryption_key is a password, derive a key from it
            if len(self.encryption_key) < 32:
                password = self.encryption_key.encode()
                salt = b'ai_context_simulator_salt'  # In production, use random salt
                kdf = PBKDF2HMAC(
                    algorithm=hashes.SHA256(),
                    length=32,
                    salt=salt,
                    iterations=100000,
                )
                key = base64.urlsafe_b64encode(kdf.derive(password))
            else:
                # Assume it's already a proper key
                key = self.encryption_key.encode()
                
            self._cipher_suite = Fernet(key)
            logger.info("Encryption enabled for credentials")
        except Exception as e:
            logger.warning(f"Failed to setup encryption: {e}")
            self._cipher_suite = None
    
    def _encrypt_data(self, data: str) -> str:
        """Encrypt sensitive data."""
        if not self._cipher_suite:
            return data
        try:
            encrypted = self._cipher_suite.encrypt(data.encode())
            return base64.urlsafe_b64encode(encrypted).decode()
        except Exception as e:
            logger.error(f"Failed to encrypt data: {e}")
            return data
    
    def _decrypt_data(self, encrypted_data: str) -> str:
        """Decrypt sensitive data."""
        if not self._cipher_suite:
            return encrypted_data
        try:
            # Check if data is encrypted (base64 encoded)
            try:
                decoded = base64.urlsafe_b64decode(encrypted_data.encode())
                decrypted = self._cipher_suite.decrypt(decoded)
                return decrypted.decode()
            except:
                # Data might not be encrypted, return as-is
                return encrypted_data
        except Exception as e:
            logger.error(f"Failed to decrypt data: {e}")
            return encrypted_data
        
    def _find_credentials_file(self, provided_path: Optional[str]) -> Path:
        """Find the credentials file in standard locations."""
        if provided_path:
            path = Path(provided_path)
            if path.exists():
                return path
            raise FileNotFoundError(f"Credentials file not found at: {provided_path}")
        
        # Search in standard locations
        search_paths = [
            Path("credentials.yaml"),
            Path(".kiro/specs/ai-context-failure-simulator/credentials.yaml"),
            Path("config/credentials.yaml"),
            Path.home() / ".ai-context-simulator" / "credentials.yaml",
        ]
        
        for path in search_paths:
            if path.exists():
                logger.info(f"Found credentials file at: {path}")
                return path
                
        raise FileNotFoundError(
            f"Credentials file not found in any of these locations: {search_paths}"
        )
    
    def load_credentials(self) -> CredentialsConfig:
        """Load and validate credentials from file."""
        if self._credentials is not None:
            return self._credentials
            
        try:
            with open(self.credentials_path, 'r', encoding='utf-8') as f:
                data = yaml.safe_load(f)
                
            # Decrypt sensitive fields if encryption is enabled
            self._decrypt_credentials(data)
            
            # Apply environment variable overrides
            self._apply_env_overrides(data)
            
            self._credentials = CredentialsConfig(**data)
            logger.info("Credentials loaded successfully")
            return self._credentials
            
        except Exception as e:
            logger.error(f"Failed to load credentials: {e}")
            raise
    
    def _decrypt_credentials(self, data: Dict[str, Any]) -> None:
        """Decrypt sensitive credential fields."""
        if not self._cipher_suite:
            return
            
        sensitive_fields = [
            ("weaviate", "api_key"),
            ("google_ai", "api_key"),
            ("openai", "api_key"),
            ("anthropic", "api_key"),
        ]
        
        for section, field in sensitive_fields:
            if section in data and field in data[section]:
                data[section][field] = self._decrypt_data(data[section][field])
    
    def save_encrypted_credentials(self, credentials: CredentialsConfig) -> None:
        """Save credentials with encryption for sensitive fields."""
        if not self._cipher_suite:
            logger.warning("No encryption key provided, saving credentials in plain text")
        
        # Convert to dict
        data = credentials.model_dump()
        
        # Encrypt sensitive fields
        if self._cipher_suite:
            sensitive_fields = [
                ("weaviate", "api_key"),
                ("google_ai", "api_key"),
                ("openai", "api_key"),
                ("anthropic", "api_key"),
            ]
            
            for section, field in sensitive_fields:
                if section in data and field in data[section] and data[section][field]:
                    data[section][field] = self._encrypt_data(data[section][field])
        
        # Save to file
        with open(self.credentials_path, 'w', encoding='utf-8') as f:
            yaml.dump(data, f, default_flow_style=False, sort_keys=False)
        
        logger.info(f"Credentials saved to {self.credentials_path}")
    
    def generate_encryption_key(self) -> str:
        """Generate a new encryption key."""
        key = Fernet.generate_key()
        return key.decode()
    
    def setup_google_service_account(self, service_account_path: str) -> None:
        """Set up Google Cloud service account authentication."""
        if not Path(service_account_path).exists():
            raise FileNotFoundError(f"Service account file not found: {service_account_path}")
        
        # Load and validate service account JSON
        with open(service_account_path, 'r') as f:
            service_account_data = json.load(f)
        
        required_fields = ["type", "project_id", "private_key_id", "private_key", "client_email"]
        missing_fields = [field for field in required_fields if field not in service_account_data]
        
        if missing_fields:
            raise ValueError(f"Invalid service account file. Missing fields: {missing_fields}")
        
        # Update credentials with service account info
        if self._credentials:
            self._credentials.google_ai.service_account_json = service_account_data
            self._credentials.google_ai.project_id = service_account_data["project_id"]
        
        logger.info("Google Cloud service account configured successfully")
    
    def _apply_env_overrides(self, data: Dict[str, Any]) -> None:
        """Apply environment variable overrides to credentials."""
        env_mappings = {
            "WEAVIATE_API_KEY": ("weaviate", "api_key"),
            "GOOGLE_AI_API_KEY": ("google_ai", "api_key"),
            "GOOGLE_APPLICATION_CREDENTIALS": ("google_ai", "service_account_path"),
            "GOOGLE_CLOUD_PROJECT": ("google_ai", "project_id"),
            "OPENAI_API_KEY": ("openai", "api_key"),
            "ANTHROPIC_API_KEY": ("anthropic", "api_key"),
            "MLFLOW_TRACKING_URI": ("mlflow", "tracking_uri"),
        }
        
        for env_var, (section, key) in env_mappings.items():
            value = os.getenv(env_var)
            if value:
                if section not in data:
                    data[section] = {}
                data[section][key] = value
                logger.info(f"Applied environment override for {section}.{key}")
        
        # Special handling for Google service account JSON from environment
        google_service_account_json = os.getenv("GOOGLE_SERVICE_ACCOUNT_JSON")
        if google_service_account_json:
            try:
                service_account_data = json.loads(google_service_account_json)
                if "google_ai" not in data:
                    data["google_ai"] = {}
                data["google_ai"]["service_account_json"] = service_account_data
                data["google_ai"]["project_id"] = service_account_data.get("project_id", data["google_ai"].get("project_id"))
                logger.info("Applied Google service account JSON from environment")
            except json.JSONDecodeError as e:
                logger.error(f"Invalid JSON in GOOGLE_SERVICE_ACCOUNT_JSON: {e}")
    
    def get_weaviate_config(self) -> WeaviateConfig:
        """Get Weaviate configuration."""
        return self.load_credentials().weaviate
    
    def get_google_ai_config(self) -> GoogleAIConfig:
        """Get Google AI configuration."""
        return self.load_credentials().google_ai
    
    def get_mlflow_config(self) -> MLflowConfig:
        """Get MLflow configuration."""
        return self.load_credentials().mlflow
    
    def get_openai_config(self) -> OpenAIConfig:
        """Get OpenAI configuration."""
        return self.load_credentials().openai
    
    def get_anthropic_config(self) -> AnthropicConfig:
        """Get Anthropic configuration."""
        return self.load_credentials().anthropic
    
    def validate_credentials(self) -> Dict[str, bool]:
        """Validate that required credentials are present."""
        creds = self.load_credentials()
        validation_results = {}
        
        # Check Weaviate
        validation_results["weaviate"] = bool(
            creds.weaviate.api_key and 
            creds.weaviate.rest_endpoint
        )
        
        # Check Google AI
        validation_results["google_ai"] = bool(creds.google_ai.api_key)
        
        # Check MLflow
        validation_results["mlflow"] = bool(creds.mlflow.tracking_uri)
        
        # Check optional providers
        validation_results["openai"] = bool(creds.openai.api_key)
        validation_results["anthropic"] = bool(creds.anthropic.api_key)
        
        return validation_results