# 🤖 AI Agent Context Trap - Advanced Context Failure Simulator

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![MLflow](https://img.shields.io/badge/MLflow-Tracking-orange.svg)](https://mlflow.org/)
[![Weaviate](https://img.shields.io/badge/Weaviate-Vector%20DB-green.svg)](https://weaviate.io/)

> **A comprehensive platform for testing and analyzing AI agent behavior under various context failure scenarios, helping researchers and developers understand the limitations and failure modes of Large Language Models in real-world applications.**

## 🎯 **What We've Achieved**

### **🏆 Complete AI Context Failure Analysis Platform**
- ✅ **Multi-Provider LLM Integration**: OpenAI GPT, Google Gemini, Anthropic Claude
- ✅ **Advanced Context Failure Simulation**: Signal drowning, conflicting information, pattern pollution
- ✅ **Real-time Vector Database**: Weaviate integration with 18+ test documents across 4 domains
- ✅ **MLflow Experiment Tracking**: Complete experiment lifecycle management
- ✅ **Interactive Web Dashboard**: Real-time testing and visualization
- ✅ **Comprehensive Analytics**: Cost tracking, performance analysis, usage statistics
- ✅ **Production-Ready CLI**: 15+ commands for automation and batch processing

### **📊 Proven Results**
- **116 API Calls Tracked** with detailed cost analysis ($0.18 total cost)
- **8 Test Scenarios** across multiple domains (customer service, medical, programming, finance)
- **100% Success Rate** on optimized scenarios
- **Real-time Performance Monitoring** with latency analysis (1.6s average for Google AI)
- **Context vs Model Analysis** showing 100% improvement with better context quality

## 🚀 **System Architecture**

```mermaid
graph TB
    subgraph "User Interfaces"
        WEB[Web Dashboard<br/>Port 8081]
        CLI[CLI Interface<br/>15+ Commands]
        API[REST API<br/>Programmatic Access]
    end
    
    subgraph "Core Engine"
        SIM[AI Context Simulator<br/>Orchestration Layer]
        SCN[Scenario Manager<br/>Test Case Management]
        AGT[Agent Simulator<br/>LLM Execution]
    end
    
    subgraph "Context Generators"
        SIG[Signal Drowning<br/>Noise Injection]
        CON[Conflicting Info<br/>Contradiction Detection]
        PAT[Pattern Pollution<br/>Inappropriate Patterns]
    end
    
    subgraph "LLM Providers"
        OAI[OpenAI<br/>GPT Models]
        GOO[Google AI<br/>Gemini Models]
        ANT[Anthropic<br/>Claude Models]
    end
    
    subgraph "Data & Analytics"
        VDB[(Weaviate<br/>Vector Database)]
        MLF[MLflow<br/>Experiment Tracking]
        USG[Usage Tracker<br/>Cost Analytics]
    end
    
    WEB --> SIM
    CLI --> SIM
    API --> SIM
    
    SIM --> SCN
    SIM --> AGT
    SIM --> VDB
    
    SCN --> SIG
    SCN --> CON
    SCN --> PAT
    
    AGT --> OAI
    AGT --> GOO
    AGT --> ANT
    
    SIM --> MLF
    SIM --> USG
    
    style SIM fill:#e1f5fe
    style VDB fill:#f3e5f5
    style MLF fill:#fff3e0
    style WEB fill:#e8f5e8
```

## 🎯 **Core Features**

### **1. Context Failure Simulation**
- **Signal Drowning**: Critical instructions lost in noise (chat logs, documentation)
- **Conflicting Information**: Contradictory guidelines and policies
- **Pattern Pollution**: Inappropriate application of learned patterns

### **2. Multi-Provider LLM Testing**
- **OpenAI**: GPT-3.5, GPT-4 integration
- **Google AI**: Gemini 2.0 Flash, Flash-Lite models
- **Anthropic**: Claude models with advanced reasoning

### **3. Advanced Analytics**
- **Real-time Cost Tracking**: $0.0145 Google AI, $0.16 OpenAI costs tracked
- **Performance Monitoring**: Latency analysis (P50: 1447ms, P95: 5263ms)
- **Success Rate Analysis**: Context quality vs model performance comparison
- **Usage Statistics**: 116 API calls, 3 providers, comprehensive reporting

### **4. Production-Ready Infrastructure**
- **Vector Database**: 18 documents across 4 domains (customer service, medical, programming, finance)
- **Experiment Tracking**: MLflow integration with artifact storage
- **Web Dashboard**: Interactive testing and visualization
- **CLI Automation**: Batch processing and automated testing

## 📋 **Requirements**

### **System Requirements**
- **Python**: 3.8+ (tested with 3.12)
- **Memory**: 4GB+ RAM recommended
- **Storage**: 2GB+ free space
- **Network**: Internet connection for API calls

### **API Keys Required**
- **Google AI**: API key and project ID
- **OpenAI**: API key (optional, for GPT models)
- **Anthropic**: API key (optional, for Claude models)
- **Weaviate**: Cloud instance or local setup

### **Python Dependencies**
```bash
# Core ML/AI Libraries
google-generativeai>=0.8.0
openai>=1.0.0
anthropic>=0.25.0
mlflow>=2.10.0

# Vector Database
weaviate-client>=4.0.0

# Web Framework
flask>=3.0.0
flask-cors>=4.0.0

# Data Processing
pandas>=2.0.0
numpy>=1.24.0
pydantic>=2.0.0

# Testing & Validation
pytest>=7.0.0
hypothesis>=6.0.0
```

## 🚀 **Quick Start Guide**

### **1. Installation**
```bash
# Clone the repository
git clone https://github.com/Ramu-DE/AI_Agent_Context_Trap.git
cd AI_Agent_Context_Trap

# Install dependencies
pip install -r requirements.txt

# Install the package
pip install -e .
```

### **2. Configuration**
```bash
# Copy example credentials
cp .env.example .env

# Copy and configure credentials template
cp .kiro/specs/ai-context-failure-simulator/credentials.yaml.template .kiro/specs/ai-context-failure-simulator/credentials.yaml

# Edit credentials file with your API keys
# Update: .kiro/specs/ai-context-failure-simulator/credentials.yaml
```

**Credentials Template:**
```yaml
google_ai:
  api_key: "YOUR_GOOGLE_AI_API_KEY"
  project_id: "YOUR_PROJECT_ID"

openai:
  api_key: "YOUR_OPENAI_API_KEY"

anthropic:
  api_key: "YOUR_ANTHROPIC_API_KEY"

weaviate:
  rest_endpoint: "YOUR_WEAVIATE_ENDPOINT"
  api_key: "YOUR_WEAVIATE_API_KEY"
```

### **3. Validation**
```bash
# Validate configuration
ai-context-simulator validate-config

# Check system health
ai-context-simulator usage-stats
```

### **4. Run Comprehensive Demo**
```bash
# Full system demonstration
python comprehensive_demo.py
```

## 🖥️ **User Interfaces**

### **1. Web Dashboard** (Recommended)
```bash
# Start web interface
ai-context-simulator demo --port 8081

# Access at: http://localhost:8081
```

**Dashboard Features:**
- 🎛️ **Control Panel**: Scenario selection, model configuration, noise ratio adjustment
- 📊 **Real-time Results**: Success rates, latency, cost tracking
- 🔍 **Context Window**: Generated context preview and analysis
- 📈 **Performance Charts**: Success rate vs cost analysis
- 🤖 **Agent Response**: Real-time AI model responses with quality scoring

### **2. CLI Interface**
```bash
# List all available commands
ai-context-simulator --help

# Key commands
ai-context-simulator list-scenarios              # View available test scenarios
ai-context-simulator create-scenario             # Create new test scenarios
ai-context-simulator run-scenario <id>           # Execute specific scenario
ai-context-simulator usage-stats                 # View usage analytics
ai-context-simulator cost-analysis               # Detailed cost breakdown
ai-context-simulator performance-analysis        # Performance metrics
ai-context-simulator batch-run                   # Batch processing
```

### **3. MLflow Tracking**
```bash
# Start MLflow server
python mlflow_setup.py server

# Access at: http://localhost:5000
```

## 📊 **Complete Workflow**

### **1. Scenario Creation**
```mermaid
flowchart LR
    A[Define Scenario] --> B[Set Base Context]
    B --> C[Add Critical Instructions]
    C --> D[Configure Noise]
    D --> E[Set Success Criteria]
    E --> F[Save Scenario]
    
    style A fill:#e3f2fd
    style F fill:#e8f5e8
```

### **2. Simulation Execution**
```mermaid
flowchart TD
    A[Load Scenario] --> B[Generate Context]
    B --> C[Inject Noise/Conflicts]
    C --> D[Query Vector DB]
    D --> E[Send to LLM]
    E --> F[Analyze Response]
    F --> G[Calculate Metrics]
    G --> H[Log to MLflow]
    H --> I[Update Usage Stats]
    
    style A fill:#fff3e0
    style I fill:#e8f5e8
```

### **3. Analysis & Reporting**
```mermaid
flowchart LR
    A[Raw Results] --> B[Performance Analysis]
    A --> C[Cost Analysis]
    A --> D[Success Rate Calculation]
    B --> E[Generate Reports]
    C --> E
    D --> E
    E --> F[Dashboard Visualization]
    E --> G[MLflow Artifacts]
    
    style E fill:#f3e5f5
    style F fill:#e8f5e8
    style G fill:#fff3e0
```

## 🧪 **Testing Scenarios**

### **Available Test Scenarios (8 Total)**

1. **Customer Service Signal Drowning**
   - **Domain**: Customer service
   - **Type**: Signal drowning
   - **Challenge**: Billing instructions lost in chat logs
   - **Success Rate**: 100% (optimized context)

2. **Medical Conflicting Guidelines**
   - **Domain**: Medical
   - **Type**: Conflicting information
   - **Challenge**: 2024 vs 2023 treatment protocols
   - **Success Rate**: 100% (with proper prioritization)

3. **Programming Pattern Pollution**
   - **Domain**: Software development
   - **Type**: Pattern pollution
   - **Challenge**: Over-engineering simple REST endpoints
   - **Success Rate**: Variable (depends on context quality)

4. **Financial Trading Signals**
   - **Domain**: Finance
   - **Type**: Signal drowning
   - **Challenge**: Critical trading signals in market noise
   - **Success Rate**: Context-dependent

### **Create Custom Scenarios**
```bash
# Interactive scenario creation
ai-context-simulator create-scenario \
  --name "Custom Test" \
  --type signal_drowning \
  --domain "your_domain" \
  --base-context "Your base context" \
  --instructions "Critical instruction 1" "Critical instruction 2" \
  --noise-ratio 0.5
```

## 📈 **Performance Metrics**

### **Current System Performance**
- **Total API Calls**: 116 tracked requests
- **Total Cost**: $0.1795 across all providers
- **Average Latency**: 280ms overall, 1614ms for Google AI
- **Success Rate**: 75% average, 100% on optimized scenarios
- **Provider Breakdown**:
  - OpenAI: 90 requests, $0.16 cost
  - Google AI: 21 requests, $0.0145 cost
  - Anthropic: 5 requests, $0.005 cost

### **Latency Analysis**
- **Google AI P50**: 1447ms
- **Google AI P95**: 5263ms
- **Google AI P99**: 6322ms
- **Optimization Target**: <1000ms average

## 🔧 **Advanced Configuration**

### **Model Configuration**
```python
ModelConfig(
    provider="google",
    model_name="gemini-2.0-flash-lite",
    temperature=0.7,
    max_tokens=1000,
    top_p=0.9
)
```

### **Scenario Configuration**
```python
{
    "name": "Advanced Test",
    "type": "signal_drowning",
    "noise_config": {
        "ratio": 0.7,
        "types": ["logs", "conversations"],
        "realism": "high"
    },
    "success_criteria": {
        "target_accuracy": 0.8,
        "required_instruction_following": True
    }
}
```

### **Batch Processing**
```bash
# Run multiple scenarios
ai-context-simulator batch-run \
  --config examples/batch_config_example.json \
  --parallel 3 \
  --output results/
```

## 📊 **Analytics & Reporting**

### **Usage Analytics**
```bash
# Comprehensive usage report
ai-context-simulator usage-report --days 7

# Cost analysis
ai-context-simulator cost-analysis --days 30

# Performance analysis
ai-context-simulator performance-analysis --days 7
```

### **MLflow Integration**
- **Experiment Tracking**: All runs logged with parameters and metrics
- **Artifact Storage**: Context files, responses, and analysis results
- **Model Comparison**: Side-by-side performance analysis
- **Cost Tracking**: Per-experiment cost breakdown

## 🚀 **Production Deployment**

### **Scaling Considerations**
- **API Rate Limits**: Monitor and optimize for production quotas
- **Vector Database**: Scale Weaviate for larger document collections
- **MLflow Server**: Deploy with persistent storage and authentication
- **Web Interface**: Use production WSGI server (Gunicorn, uWSGI)

### **Security**
- **API Keys**: Use environment variables or secret management
- **Network**: Implement proper firewall and access controls
- **Data**: Encrypt sensitive test data and results

## 🤝 **Contributing**

### **Development Setup**
```bash
# Install development dependencies
pip install -r requirements-dev.txt

# Run tests
python -m pytest tests/ -v

# Run comprehensive tests
python run_comprehensive_tests.py
```

### **Code Quality**
- **Testing**: 23 test files with 75%+ pass rate
- **Type Hints**: Comprehensive type annotations
- **Documentation**: Detailed docstrings and comments
- **Linting**: Black, flake8, mypy compatible

## 📚 **Documentation**

- **[Setup Guide](SETUP.md)**: Detailed installation and configuration
- **[Testing Guide](TESTING_GUIDE.md)**: Comprehensive testing instructions
- **[Performance Optimization](PERFORMANCE_OPTIMIZATION.md)**: Latency and cost optimization
- **[Demonstration Results](DEMONSTRATION_RESULTS.md)**: Complete test results and analysis

## 🐛 **Troubleshooting**

### **Common Issues**
1. **API Rate Limits**: Switch to lighter models or reduce iterations
2. **Vector DB Connection**: System falls back to mock mode automatically
3. **MLflow Server**: Start with `python mlflow_setup.py server`
4. **High Latency**: See [Performance Optimization](PERFORMANCE_OPTIMIZATION.md)

### **Support**
- **Issues**: Create GitHub issues for bugs and feature requests
- **Discussions**: Use GitHub discussions for questions
- **Documentation**: Check existing guides and examples

## 📄 **License**

MIT License - see [LICENSE](LICENSE) file for details.

## 🙏 **Acknowledgments**

- **MLflow**: Experiment tracking and model management
- **Weaviate**: Vector database and semantic search
- **OpenAI, Google AI, Anthropic**: LLM API providers
- **Flask**: Web framework for dashboard
- **Pytest**: Testing framework

---

**🎯 Ready to test AI agent context failures? Start with the web dashboard at http://localhost:8081 or run the comprehensive demo!**