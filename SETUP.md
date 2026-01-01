# AI Context Failure Simulator - Setup Guide

## Quick Start

1. **Install the package:**
   ```bash
   pip install -e .
   ```

2. **Validate configuration:**
   ```bash
   ai-context-simulator validate-config
   ```

3. **Create a test scenario:**
   ```bash
   ai-context-simulator create-scenario \
     --scenario-type signal_drowning \
     --name "My First Scenario" \
     --description "Testing signal drowning with noise" \
     --noise-ratio 0.8
   ```

4. **List scenarios:**
   ```bash
   ai-context-simulator list-scenarios
   ```

## Configuration

### Credentials
The system uses the existing `credentials.yaml` file at `.kiro/specs/ai-context-failure-simulator/credentials.yaml` which contains:
- Weaviate vector database configuration
- Google AI API keys
- MLflow tracking configuration
- Placeholders for OpenAI and Anthropic keys

### Environment Variables
You can override credentials using environment variables:
- `WEAVIATE_API_KEY`
- `GOOGLE_AI_API_KEY`
- `OPENAI_API_KEY`
- `ANTHROPIC_API_KEY`
- `MLFLOW_TRACKING_URI`

### Settings
Application settings can be configured via environment variables with the `AI_CONTEXT_` prefix:
- `AI_CONTEXT_ENVIRONMENT` (development/production)
- `AI_CONTEXT_DEBUG` (true/false)
- `AI_CONTEXT_LOG_LEVEL` (DEBUG/INFO/WARNING/ERROR)
- `AI_CONTEXT_WEB_PORT` (default: 8080)

## Directory Structure

The system creates the following directories automatically:
- `data/scenarios/` - Stored scenario configurations
- `data/results/` - Simulation results
- `data/logs/` - Application logs
- `data/cache/` - Temporary cache files

## MLflow Setup

### Local MLflow Server
To start a local MLflow tracking server:
```bash
python mlflow_setup.py server
```

This will start MLflow at `http://localhost:5000`

### MLflow Configuration
The system automatically creates an experiment named "ai-context-failure-experiments" when first used.

## Development

### Running Tests
```bash
pytest tests/ -v
```

### Code Formatting
```bash
make format
```

### Linting
```bash
make lint
```

### Using Makefile
```bash
make help           # Show available commands
make install-dev    # Install in development mode
make dev-setup      # Complete development setup
make validate       # Validate configuration
```

## Project Structure

```
src/ai_context_simulator/
├── __init__.py              # Main package exports
├── cli.py                   # Command line interface
├── config/                  # Configuration management
│   ├── credentials.py       # Secure credentials handling
│   ├── settings.py          # Application settings
│   └── logging_config.py    # Logging configuration
├── core/                    # Core business logic
│   ├── models.py            # Data models
│   ├── scenario_manager.py  # Scenario management
│   └── agent_simulator.py   # Agent simulation
├── generators/              # Context generation (placeholder)
├── integrations/            # External services (placeholder)
├── web/                     # Web interface (placeholder)
└── utils/                   # Utilities (placeholder)
```

## Next Steps

This completes Task 1 of the implementation plan. The project structure is now set up with:

✅ Python package structure with proper organization  
✅ Configuration management for API keys and settings  
✅ Secure credentials file with encryption support  
✅ Logging and environment configuration  
✅ MLflow integration for experiment tracking  
✅ CLI interface for basic operations  
✅ Core data models and placeholder implementations  
✅ Testing framework setup  

You can now proceed to implement the remaining tasks:
- Task 2: Core data models and validation
- Task 3: Scenario management system
- Task 4: Context generation engines
- And so on...

Each task builds upon this foundation and can be implemented incrementally.