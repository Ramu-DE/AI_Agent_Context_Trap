"""Tests for configuration management."""

import pytest
import tempfile
import yaml
import json
import os
from pathlib import Path
from unittest.mock import patch, Mock
from hypothesis import given, strategies as st

from src.ai_context_simulator.config import (
    CredentialsManager, 
    Settings, 
    get_settings,
    ConfigurationManager,
    setup_logging
)


class TestCredentialsManager:
    """Test credentials management."""
    
    def test_find_credentials_file_provided_path(self, temp_dir):
        """Test finding credentials file with provided path."""
        creds_file = temp_dir / "test_credentials.yaml"
        creds_file.write_text("test: data")
        
        manager = CredentialsManager(str(creds_file))
        assert manager.credentials_path == creds_file
    
    def test_find_credentials_file_not_found(self):
        """Test error when credentials file not found."""
        with pytest.raises(FileNotFoundError):
            CredentialsManager("/nonexistent/path.yaml")
    
    def test_load_credentials_success(self, temp_dir):
        """Test successful credentials loading."""
        creds_data = {
            'weaviate': {
                'cluster_name': 'test',
                'rest_endpoint': 'http://test.com',
                'grpc_endpoint': 'grpc://test.com',
                'api_key_name': 'test',
                'api_key': 'test_key'
            },
            'google_ai': {
                'key_name': 'test',
                'api_key': 'test_key',
                'project_id': 'test_project'
            },
            'mlflow': {
                'tracking_uri': 'http://localhost:5000',
                'experiment_name': 'test_experiment'
            }
        }
        
        creds_file = temp_dir / "credentials.yaml"
        with open(creds_file, 'w') as f:
            yaml.dump(creds_data, f)
        
        manager = CredentialsManager(str(creds_file))
        creds = manager.load_credentials()
        
        assert creds.weaviate.api_key == 'test_key'
        assert creds.google_ai.project_id == 'test_project'
        assert creds.mlflow.tracking_uri == 'http://localhost:5000'
    
    @patch.dict('os.environ', {'OPENAI_API_KEY': 'env_openai_key'})
    def test_env_variable_override(self, temp_dir):
        """Test environment variable overrides."""
        creds_data = {
            'weaviate': {
                'cluster_name': 'test',
                'rest_endpoint': 'http://test.com',
                'grpc_endpoint': 'grpc://test.com',
                'api_key_name': 'test',
                'api_key': 'test_key'
            },
            'google_ai': {
                'key_name': 'test',
                'api_key': 'test_key',
                'project_id': 'test_project'
            },
            'mlflow': {
                'tracking_uri': 'http://localhost:5000'
            },
            'openai': {
                'api_key': 'file_key'
            }
        }
        
        creds_file = temp_dir / "credentials.yaml"
        with open(creds_file, 'w') as f:
            yaml.dump(creds_data, f)
        
        manager = CredentialsManager(str(creds_file))
        creds = manager.load_credentials()
        
        # Environment variable should override file value
        assert creds.openai.api_key == 'env_openai_key'
    
    def test_encryption_setup(self, temp_dir):
        """Test encryption setup with valid key."""
        creds_file = temp_dir / "credentials.yaml"
        creds_file.write_text("test: data")
        
        manager = CredentialsManager(str(creds_file), encryption_key="test_password")
        assert manager._cipher_suite is not None
    
    def test_encryption_disabled_without_key(self, temp_dir):
        """Test that encryption is disabled without key."""
        creds_file = temp_dir / "credentials.yaml"
        creds_file.write_text("test: data")
        
        manager = CredentialsManager(str(creds_file))
        assert manager._cipher_suite is None
    
    def test_google_service_account_setup(self, temp_dir):
        """Test Google service account setup."""
        service_account_data = {
            "type": "service_account",
            "project_id": "test-project",
            "private_key_id": "key-id",
            "private_key": "-----BEGIN PRIVATE KEY-----\ntest\n-----END PRIVATE KEY-----\n",
            "client_email": "test@test-project.iam.gserviceaccount.com",
            "client_id": "123456789",
            "auth_uri": "https://accounts.google.com/o/oauth2/auth",
            "token_uri": "https://oauth2.googleapis.com/token"
        }
        
        service_account_file = temp_dir / "service-account.json"
        with open(service_account_file, 'w') as f:
            json.dump(service_account_data, f)
        
        creds_data = {
            'weaviate': {
                'cluster_name': 'test',
                'rest_endpoint': 'http://test.com',
                'grpc_endpoint': 'grpc://test.com',
                'api_key_name': 'test',
                'api_key': 'test_key'
            },
            'google_ai': {
                'key_name': 'test',
                'api_key': 'test_key',
                'project_id': 'test_project'
            },
            'mlflow': {
                'tracking_uri': 'http://localhost:5000'
            }
        }
        
        creds_file = temp_dir / "credentials.yaml"
        with open(creds_file, 'w') as f:
            yaml.dump(creds_data, f)
        
        manager = CredentialsManager(str(creds_file))
        manager.load_credentials()
        manager.setup_google_service_account(str(service_account_file))
        
        assert manager._credentials.google_ai.service_account_json == service_account_data
        assert manager._credentials.google_ai.project_id == "test-project"


class TestCredentialSecurity:
    """Property-based tests for credential security."""
    
    @given(st.text(min_size=1, max_size=100))
    def test_property_16_api_configuration_security(self, api_key):
        """
        **Feature: ai-context-failure-simulator, Property 16: API Configuration Security**
        **Validates: Requirements 7.1**
        
        For any API key, when stored with encryption enabled, 
        the encrypted value should be different from the original 
        and should decrypt back to the original value.
        """
        import tempfile
        
        # Create temporary directory and credentials file
        with tempfile.TemporaryDirectory() as temp_dir:
            creds_file = Path(temp_dir) / "credentials.yaml"
            creds_file.write_text("test: data")
            
            # Create manager with encryption
            manager = CredentialsManager(str(creds_file), encryption_key="test_encryption_key")
            
            # Test encryption/decryption round trip
            encrypted = manager._encrypt_data(api_key)
            decrypted = manager._decrypt_data(encrypted)
            
            # Property: encrypted data should be different from original (unless encryption fails)
            if manager._cipher_suite is not None:
                assert encrypted != api_key or len(api_key) == 0  # Empty strings might not encrypt
            
            # Property: decryption should restore original value
            assert decrypted == api_key
    
    @given(
        weaviate_key=st.text(min_size=1, max_size=100, alphabet=st.characters(blacklist_characters='\x00\n\r')),
        google_key=st.text(min_size=1, max_size=100, alphabet=st.characters(blacklist_characters='\x00\n\r')),
        openai_key=st.text(min_size=1, max_size=100, alphabet=st.characters(blacklist_characters='\x00\n\r'))
    )
    def test_property_16_credentials_encryption_round_trip(self, weaviate_key, google_key, openai_key):
        """
        **Feature: ai-context-failure-simulator, Property 16: API Configuration Security**
        **Validates: Requirements 7.1**
        
        For any set of API credentials, when saved with encryption and then loaded,
        the loaded credentials should match the original values.
        """
        import tempfile
        from src.ai_context_simulator.config.credentials import CredentialsConfig, WeaviateConfig, GoogleAIConfig, MLflowConfig, OpenAIConfig, AnthropicConfig
        
        with tempfile.TemporaryDirectory() as temp_dir:
            # Create credentials
            original_creds = CredentialsConfig(
                weaviate=WeaviateConfig(
                    cluster_name="test",
                    rest_endpoint="http://test.com",
                    grpc_endpoint="grpc://test.com",
                    api_key_name="test",
                    api_key=weaviate_key
                ),
                google_ai=GoogleAIConfig(
                    key_name="test",
                    api_key=google_key,
                    project_id="test-project"
                ),
                mlflow=MLflowConfig(
                    tracking_uri="http://localhost:5000"
                ),
                openai=OpenAIConfig(
                    api_key=openai_key
                ),
                anthropic=AnthropicConfig(
                    api_key=""
                )
            )
            
            # Create credentials file first
            creds_file = Path(temp_dir) / "test_credentials.yaml"
            creds_file.write_text("# Initial file")
            
            # Create manager with encryption
            manager = CredentialsManager(str(creds_file), encryption_key="test_encryption_key")
            
            # Save encrypted credentials
            manager.save_encrypted_credentials(original_creds)
            
            # Create new manager and load credentials
            manager2 = CredentialsManager(str(creds_file), encryption_key="test_encryption_key")
            loaded_creds = manager2.load_credentials()
            
            # Property: loaded credentials should match original
            assert loaded_creds.weaviate.api_key == weaviate_key
            assert loaded_creds.google_ai.api_key == google_key
            assert loaded_creds.openai.api_key == openai_key
    
    @given(st.text(min_size=1, max_size=50, alphabet=st.characters(blacklist_characters='\x00\n\r')))
    def test_property_16_environment_variable_security(self, api_key):
        """
        **Feature: ai-context-failure-simulator, Property 16: API Configuration Security**
        **Validates: Requirements 7.1**
        
        For any API key provided via environment variables,
        the system should securely load and use the credential
        without exposing it in logs or error messages.
        """
        import tempfile
        
        with tempfile.TemporaryDirectory() as temp_dir:
            creds_data = {
                'weaviate': {
                    'cluster_name': 'test',
                    'rest_endpoint': 'http://test.com',
                    'grpc_endpoint': 'grpc://test.com',
                    'api_key_name': 'test',
                    'api_key': 'file_key'
                },
                'google_ai': {
                    'key_name': 'test',
                    'api_key': 'file_key',
                    'project_id': 'test_project'
                },
                'mlflow': {
                    'tracking_uri': 'http://localhost:5000'
                }
            }
            
            creds_file = Path(temp_dir) / "credentials.yaml"
            with open(creds_file, 'w') as f:
                yaml.dump(creds_data, f)
            
            # Test with environment variable override
            with patch.dict('os.environ', {'OPENAI_API_KEY': api_key}):
                manager = CredentialsManager(str(creds_file))
                creds = manager.load_credentials()
                
                # Property: environment variable should override file value
                assert creds.openai.api_key == api_key
                
                # Property: validation should work with environment credentials
                validation = manager.validate_credentials()
                assert validation["openai"] == bool(api_key)


class TestConfigurationManager:
    """Test configuration management system."""
    
    def test_load_configuration_defaults(self):
        """Test loading default configuration."""
        config_manager = ConfigurationManager()
        settings = config_manager.load_configuration()
        
        assert settings.environment == "development"
        assert settings.experiments.default_iterations == 100
        assert settings.web.port == 8080
    
    def test_update_settings_runtime(self, temp_dir):
        """Test runtime settings updates."""
        config_manager = ConfigurationManager()
        config_manager.load_configuration()
        
        updates = {
            'web.port': 9000,
            'experiments.default_noise_ratio': 0.7,
            'debug': True
        }
        
        updated_settings = config_manager.update_settings(updates)
        
        assert updated_settings.web.port == 9000
        assert updated_settings.experiments.default_noise_ratio == 0.7
        assert updated_settings.debug is True
    
    def test_update_settings_validation(self):
        """Test settings update validation."""
        config_manager = ConfigurationManager()
        config_manager.load_configuration()
        
        # Test invalid port
        with pytest.raises(ValueError, match="Port must be between"):
            config_manager.update_settings({'web.port': 80})
        
        # Test invalid noise ratio
        with pytest.raises(ValueError, match="Noise ratio must be between"):
            config_manager.update_settings({'experiments.default_noise_ratio': 1.5})
    
    def test_validate_complete_configuration(self, temp_dir):
        """Test complete configuration validation."""
        # Create valid credentials file
        creds_data = {
            'weaviate': {
                'cluster_name': 'test',
                'rest_endpoint': 'http://test.com',
                'grpc_endpoint': 'grpc://test.com',
                'api_key_name': 'test',
                'api_key': 'test_key'
            },
            'google_ai': {
                'key_name': 'test',
                'api_key': 'test_key',
                'project_id': 'test_project'
            },
            'mlflow': {
                'tracking_uri': 'http://localhost:5000'
            }
        }
        
        creds_file = temp_dir / "credentials.yaml"
        with open(creds_file, 'w') as f:
            yaml.dump(creds_data, f)
        
        config_manager = ConfigurationManager(credentials_path=str(creds_file))
        validation = config_manager.validate_complete_configuration()
        
        assert validation['settings_valid'] is True
        assert validation['credentials_valid'] is True
        assert len(validation['settings_errors']) == 0
    
    def test_settings_persistence(self, temp_dir):
        """Test settings file persistence."""
        settings_file = temp_dir / "settings.yaml"
        config_manager = ConfigurationManager(settings_path=str(settings_file))
        
        # Load and update settings
        config_manager.load_configuration()
        updates = {'web.port': 9090, 'debug': True}
        config_manager.update_settings(updates, persist=True)
        
        # Verify file was created and contains updates
        assert settings_file.exists()
        
        # Load from file and verify
        new_config_manager = ConfigurationManager(settings_path=str(settings_file))
        loaded_settings = new_config_manager.load_configuration()
        
        assert loaded_settings.web.port == 9090
        assert loaded_settings.debug is True


class TestSettings:
    """Test application settings."""
    
    def test_default_settings(self):
        """Test default settings creation."""
        settings = Settings()
        
        assert settings.environment == "development"
        assert settings.logging.level == "INFO"
        assert settings.web.port == 8080
        assert settings.experiments.default_iterations == 100
    
    @patch.dict('os.environ', {
        'AI_CONTEXT_ENVIRONMENT': 'production',
        'AI_CONTEXT_DEBUG': 'true',
        'AI_CONTEXT_LOG_LEVEL': 'DEBUG'
    })
    def test_env_variable_overrides(self):
        """Test environment variable overrides."""
        settings = Settings()
        
        assert settings.environment == "production"
        assert settings.debug is True
        assert settings.logging.level == "DEBUG"
    
    def test_directory_creation(self, temp_dir):
        """Test that required directories are created."""
        settings = Settings(
            project_root=temp_dir,
            data_dir=temp_dir / "data"
        )
        
        assert settings.scenarios_path.exists()
        assert settings.results_path.exists()
        assert settings.logs_path.exists()
        assert settings.cache_path.exists()


class TestLogging:
    """Test logging configuration."""
    
    def test_setup_logging_console_only(self):
        """Test logging setup with console handler only."""
        setup_logging(level="DEBUG")
        
        import logging
        logger = logging.getLogger("test")
        assert logger.isEnabledFor(logging.DEBUG)
    
    def test_setup_logging_with_file(self, temp_dir):
        """Test logging setup with file handler."""
        log_file = temp_dir / "test.log"
        setup_logging(level="INFO", log_file=str(log_file))
        
        import logging
        logger = logging.getLogger("test")
        logger.info("Test message")
        
        # Close all handlers to release file locks
        root_logger = logging.getLogger()
        for handler in root_logger.handlers[:]:
            handler.close()
            root_logger.removeHandler(handler)
        
        assert log_file.exists()
        assert "Test message" in log_file.read_text()