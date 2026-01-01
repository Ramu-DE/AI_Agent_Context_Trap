# AI Context Failure Simulator Makefile

.PHONY: help install install-dev test lint format clean setup-mlflow run-mlflow validate

# Default target
help:
	@echo "Available targets:"
	@echo "  install      - Install package and dependencies"
	@echo "  install-dev  - Install package in development mode with dev dependencies"
	@echo "  test         - Run tests"
	@echo "  lint         - Run linting checks"
	@echo "  format       - Format code with black"
	@echo "  clean        - Clean build artifacts"
	@echo "  setup-mlflow - Set up MLflow experiment"
	@echo "  run-mlflow   - Start local MLflow server"
	@echo "  validate     - Validate configuration"

# Installation
install:
	pip install -r requirements.txt
	pip install -e .

install-dev:
	pip install -r requirements.txt
	pip install -e ".[dev]"

# Testing
test:
	pytest tests/ -v

test-coverage:
	pytest tests/ --cov=src/ai_context_simulator --cov-report=html --cov-report=term

# Code quality
lint:
	flake8 src/ tests/
	mypy src/

format:
	black src/ tests/
	isort src/ tests/

format-check:
	black --check src/ tests/
	isort --check-only src/ tests/

# Cleanup
clean:
	rm -rf build/
	rm -rf dist/
	rm -rf *.egg-info/
	rm -rf .pytest_cache/
	rm -rf .mypy_cache/
	rm -rf htmlcov/
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete

# MLflow
setup-mlflow:
	python mlflow_setup.py

run-mlflow:
	python mlflow_setup.py server

# Configuration
validate:
	ai-context-simulator validate-config

# Development
dev-setup: install-dev
	cp .env.example .env
	@echo "Development setup complete!"
	@echo "1. Edit .env file with your configuration"
	@echo "2. Edit credentials.yaml with your API keys"
	@echo "3. Run 'make validate' to check configuration"
	@echo "4. Run 'make run-mlflow' to start MLflow server"

# Quick start
quickstart: dev-setup
	@echo "Quick start complete!"
	@echo "Run 'ai-context-simulator --help' to see available commands"