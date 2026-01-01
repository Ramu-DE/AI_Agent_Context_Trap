"""Logging configuration for the AI Context Failure Simulator."""

import logging
import logging.handlers
import sys
from pathlib import Path
from typing import Optional

from .settings import LoggingSettings


def setup_logging(
    settings: Optional[LoggingSettings] = None,
    log_file: Optional[str] = None,
    level: Optional[str] = None
) -> None:
    """Set up logging configuration for the application.
    
    Args:
        settings: LoggingSettings object with configuration
        log_file: Override log file path
        level: Override log level
    """
    if settings is None:
        settings = LoggingSettings()
    
    # Override settings if parameters provided
    if log_file:
        settings.file_path = log_file
    if level:
        settings.level = level
    
    # Convert string level to logging constant
    log_level = getattr(logging, settings.level.upper(), logging.INFO)
    
    # Create formatter
    formatter = logging.Formatter(settings.format)
    
    # Configure root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(log_level)
    
    # Clear existing handlers
    root_logger.handlers.clear()
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(log_level)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)
    
    # File handler (if specified)
    if settings.file_path:
        log_path = Path(settings.file_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        
        file_handler = logging.handlers.RotatingFileHandler(
            filename=log_path,
            maxBytes=settings.max_file_size,
            backupCount=settings.backup_count,
            encoding='utf-8'
        )
        file_handler.setLevel(log_level)
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)
    
    # Set specific logger levels for external libraries
    _configure_external_loggers()
    
    # Log startup message
    logger = logging.getLogger(__name__)
    logger.info(f"Logging configured - Level: {settings.level}, File: {settings.file_path}")


def _configure_external_loggers() -> None:
    """Configure logging levels for external libraries to reduce noise."""
    external_loggers = {
        "urllib3": logging.WARNING,
        "requests": logging.WARNING,
        "openai": logging.WARNING,
        "anthropic": logging.WARNING,
        "google": logging.WARNING,
        "weaviate": logging.WARNING,
        "mlflow": logging.WARNING,
        "flask": logging.WARNING,
        "werkzeug": logging.WARNING,
    }
    
    for logger_name, level in external_loggers.items():
        logging.getLogger(logger_name).setLevel(level)


def get_logger(name: str) -> logging.Logger:
    """Get a logger instance with the given name.
    
    Args:
        name: Logger name (typically __name__)
        
    Returns:
        Configured logger instance
    """
    return logging.getLogger(name)