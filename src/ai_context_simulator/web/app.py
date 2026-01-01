"""Flask web application for AI Context Failure Simulator demonstrations."""

import asyncio
import json
import logging
from datetime import datetime
from typing import Dict, List, Optional, Any
from flask import Flask, request, jsonify, render_template, send_from_directory
from flask_cors import CORS

from ..core.scenario_manager import ScenarioManager
from ..core.agent_simulator import AgentSimulator
from ..core.models import (
    ScenarioConfig, ModelConfig, SimulationResult, ComparisonResult,
    ScenarioType, NoiseConfig, SuccessCriteria, RealismLevel, NoiseType
)
from ..integrations.llm_interface import LLMProviderFactory, LLMProvider
from ..config.settings import get_settings

logger = logging.getLogger(__name__)


class DemoWebApp:
    """Flask web application for interactive demonstrations."""
    
    def __init__(self):
        """Initialize the web application."""
        self.app = Flask(__name__, 
                        template_folder='templates',
                        static_folder='static')
        CORS(self.app)
        
        # Initialize core components
        self.settings = get_settings()
        self.scenario_manager = ScenarioManager()
        self.agent_simulator = AgentSimulator()
        
        # Initialize LLM providers
        self._initialize_llm_providers()
        
        # Register routes
        self._register_routes()
        
        # Configure logging
        logging.basicConfig(level=logging.INFO)
        logger.info("DemoWebApp initialized")
    
    def _initialize_llm_providers(self):
        """Initialize available LLM providers."""
        try:
            # Initialize providers using factory
            factory = LLMProviderFactory()
            
            # Add available providers with proper configuration
            from ..config.credentials import CredentialsManager
            creds_manager = CredentialsManager()
            credentials = creds_manager.load_credentials()
            
            # Setup OpenAI provider if credentials available
            if hasattr(credentials, 'openai') and credentials.openai.api_key:
                try:
                    openai_config = {
                        'api_key': credentials.openai.api_key,
                        'organization': getattr(credentials.openai, 'organization', None)
                    }
                    provider = factory.create_provider(LLMProvider.OPENAI, openai_config)
                    self.agent_simulator.add_llm_provider('openai', provider)
                    logger.info("Added LLM provider: openai")
                except Exception as e:
                    logger.warning(f"Failed to initialize openai provider: {e}")
            
            # Setup Google provider if credentials available
            if hasattr(credentials, 'google_ai') and credentials.google_ai.api_key:
                try:
                    google_config = {
                        'api_key': credentials.google_ai.api_key,
                        'project_id': getattr(credentials.google_ai, 'project_id', None)
                    }
                    provider = factory.create_provider(LLMProvider.GOOGLE, google_config)
                    self.agent_simulator.add_llm_provider('google', provider)
                    logger.info("Added LLM provider: google")
                except Exception as e:
                    logger.warning(f"Failed to initialize google provider: {e}")
            
            # Setup Anthropic provider if credentials available
            if hasattr(credentials, 'anthropic') and credentials.anthropic.api_key:
                try:
                    anthropic_config = {
                        'api_key': credentials.anthropic.api_key
                    }
                    provider = factory.create_provider(LLMProvider.ANTHROPIC, anthropic_config)
                    self.agent_simulator.add_llm_provider('anthropic', provider)
                    logger.info("Added LLM provider: anthropic")
                except Exception as e:
                    logger.warning(f"Failed to initialize anthropic provider: {e}")
                    
        except Exception as e:
            logger.error(f"Error initializing LLM providers: {e}")
    
    def _register_routes(self):
        """Register Flask routes."""
        
        # Main demonstration interface
        @self.app.route('/')
        def index():
            """Main demonstration interface."""
            return render_template('index.html')
        
        @self.app.route('/comparison')
        def comparison():
            """Model comparison interface."""
            return render_template('comparison.html')
        
        @self.app.route('/scenario')
        def scenario_detail():
            """Scenario detail interface."""
            return render_template('scenario_detail.html')
        
        # API Routes
        
        @self.app.route('/api/scenarios', methods=['GET'])
        def list_scenarios():
            """List all available scenarios."""
            try:
                scenarios = asyncio.run(self.scenario_manager.list_scenarios())
                return jsonify({
                    'success': True,
                    'scenarios': [scenario.model_dump() for scenario in scenarios]
                })
            except Exception as e:
                logger.error(f"Error listing scenarios: {e}")
                return jsonify({'success': False, 'error': str(e)}), 500
        
        @self.app.route('/api/scenarios', methods=['POST'])
        def create_scenario():
            """Create a new scenario."""
            try:
                data = request.get_json()
                scenario = asyncio.run(self.scenario_manager.create_scenario(data))
                return jsonify({
                    'success': True,
                    'scenario': scenario.model_dump()
                })
            except Exception as e:
                logger.error(f"Error creating scenario: {e}")
                return jsonify({'success': False, 'error': str(e)}), 400
        
        @self.app.route('/api/scenarios/<scenario_id>', methods=['GET'])
        def get_scenario(scenario_id: str):
            """Get a specific scenario."""
            try:
                scenario = asyncio.run(self.scenario_manager.load_scenario(scenario_id))
                return jsonify({
                    'success': True,
                    'scenario': scenario.model_dump()
                })
            except FileNotFoundError:
                return jsonify({'success': False, 'error': 'Scenario not found'}), 404
            except Exception as e:
                logger.error(f"Error getting scenario {scenario_id}: {e}")
                return jsonify({'success': False, 'error': str(e)}), 500
        
        @self.app.route('/api/scenarios/<scenario_id>', methods=['PUT'])
        def update_scenario(scenario_id: str):
            """Update a scenario."""
            try:
                data = request.get_json()
                scenario = asyncio.run(self.scenario_manager.update_scenario(scenario_id, data))
                return jsonify({
                    'success': True,
                    'scenario': scenario.model_dump()
                })
            except FileNotFoundError:
                return jsonify({'success': False, 'error': 'Scenario not found'}), 404
            except Exception as e:
                logger.error(f"Error updating scenario {scenario_id}: {e}")
                return jsonify({'success': False, 'error': str(e)}), 400
        
        @self.app.route('/api/scenarios/<scenario_id>', methods=['DELETE'])
        def delete_scenario(scenario_id: str):
            """Delete a scenario."""
            try:
                asyncio.run(self.scenario_manager.delete_scenario(scenario_id))
                return jsonify({'success': True})
            except FileNotFoundError:
                return jsonify({'success': False, 'error': 'Scenario not found'}), 404
            except Exception as e:
                logger.error(f"Error deleting scenario {scenario_id}: {e}")
                return jsonify({'success': False, 'error': str(e)}), 500
        
        @self.app.route('/api/models', methods=['GET'])
        def list_models():
            """List available LLM models."""
            try:
                providers = self.agent_simulator.get_available_providers()
                models = []
                
                # Define available models for each provider
                model_configs = {
                    'openai': ['gpt-3.5-turbo', 'gpt-4', 'gpt-4-turbo'],
                    'anthropic': ['claude-3-5-sonnet-20241022', 'claude-3-5-haiku-20241022'],
                    'google': ['gemini-pro', 'gemini-1.5-flash']
                }
                
                for provider in providers:
                    if provider in model_configs:
                        for model_name in model_configs[provider]:
                            models.append({
                                'provider': provider,
                                'model_name': model_name,
                                'display_name': f"{provider.title()} {model_name}"
                            })
                
                return jsonify({
                    'success': True,
                    'models': models
                })
            except Exception as e:
                logger.error(f"Error listing models: {e}")
                return jsonify({'success': False, 'error': str(e)}), 500
        
        @self.app.route('/api/simulate', methods=['POST'])
        def run_simulation():
            """Run a scenario simulation."""
            try:
                data = request.get_json()
                scenario_id = data.get('scenario_id')
                model_config = data.get('model_config')
                iterations = data.get('iterations', 1)
                
                # Load scenario
                scenario = asyncio.run(self.scenario_manager.load_scenario(scenario_id))
                
                # Create model config
                model = ModelConfig(**model_config)
                
                # Run simulation
                result = asyncio.run(self.agent_simulator.run_scenario(scenario, model, iterations))
                
                return jsonify({
                    'success': True,
                    'result': result.model_dump()
                })
                
            except Exception as e:
                logger.error(f"Error running simulation: {e}")
                return jsonify({'success': False, 'error': str(e)}), 500
        
        @self.app.route('/api/compare', methods=['POST'])
        def run_comparison():
            """Run a comparison between multiple models."""
            try:
                data = request.get_json()
                scenario_id = data.get('scenario_id')
                model_configs = data.get('model_configs', [])
                iterations = data.get('iterations', 1)
                
                # Load scenario
                scenario = asyncio.run(self.scenario_manager.load_scenario(scenario_id))
                
                # Create model configs
                models = [ModelConfig(**config) for config in model_configs]
                
                # Run comparison
                result = asyncio.run(self.agent_simulator.run_comparison(scenario, models, iterations))
                
                return jsonify({
                    'success': True,
                    'result': result.model_dump()
                })
                
            except Exception as e:
                logger.error(f"Error running comparison: {e}")
                return jsonify({'success': False, 'error': str(e)}), 500
        
        @self.app.route('/api/parameters/adjust', methods=['POST'])
        def adjust_parameters():
            """Adjust scenario parameters in real-time."""
            try:
                data = request.get_json()
                scenario_id = data.get('scenario_id')
                parameter_updates = data.get('updates', {})
                
                # Update scenario with new parameters
                scenario = asyncio.run(self.scenario_manager.update_scenario(scenario_id, parameter_updates))
                
                # Optionally run a quick simulation to show immediate impact
                if data.get('run_simulation', False):
                    model_config = data.get('model_config')
                    if model_config:
                        model = ModelConfig(**model_config)
                        result = asyncio.run(self.agent_simulator.run_scenario(scenario, model, 1))
                        
                        return jsonify({
                            'success': True,
                            'scenario': scenario.model_dump(),
                            'simulation_result': result.model_dump()
                        })
                
                return jsonify({
                    'success': True,
                    'scenario': scenario.model_dump()
                })
                
            except Exception as e:
                logger.error(f"Error adjusting parameters: {e}")
                return jsonify({'success': False, 'error': str(e)}), 500
        
        @self.app.route('/api/context/preview', methods=['POST'])
        def preview_context():
            """Preview generated context for a scenario."""
            try:
                data = request.get_json()
                scenario_data = data.get('scenario')
                
                # Create temporary scenario
                scenario = ScenarioConfig(**scenario_data)
                
                # Generate context preview
                context_content, context_stats = asyncio.run(
                    self.agent_simulator._generate_scenario_context(scenario)
                )
                
                return jsonify({
                    'success': True,
                    'context_content': context_content,
                    'context_stats': context_stats.model_dump()
                })
                
            except Exception as e:
                logger.error(f"Error previewing context: {e}")
                return jsonify({'success': False, 'error': str(e)}), 500
        
        @self.app.route('/api/analysis/performance', methods=['POST'])
        def analyze_performance():
            """Analyze performance across multiple results."""
            try:
                data = request.get_json()
                result_ids = data.get('result_ids', [])
                
                # In a full implementation, you'd load results from storage
                # For now, return placeholder analysis
                analysis = {
                    'success_rate_trend': [0.6, 0.7, 0.8, 0.75, 0.85],
                    'cost_trend': [0.01, 0.015, 0.012, 0.018, 0.014],
                    'improvement_recommendations': [
                        "Context quality improvements show 25% better ROI than model upgrades",
                        "Signal drowning scenarios benefit most from noise reduction",
                        "Conflicting information scenarios require explicit conflict resolution"
                    ]
                }
                
                return jsonify({
                    'success': True,
                    'analysis': analysis
                })
                
            except Exception as e:
                logger.error(f"Error analyzing performance: {e}")
                return jsonify({'success': False, 'error': str(e)}), 500
        
        # Static file serving
        @self.app.route('/static/<path:filename>')
        def static_files(filename):
            """Serve static files."""
            return send_from_directory(self.app.static_folder, filename)
        
        # Error handlers
        @self.app.errorhandler(404)
        def not_found(error):
            return jsonify({'success': False, 'error': 'Not found'}), 404
        
        @self.app.errorhandler(500)
        def internal_error(error):
            return jsonify({'success': False, 'error': 'Internal server error'}), 500
    
    def run(self, host='127.0.0.1', port=5000, debug=False):
        """Run the Flask application."""
        logger.info(f"Starting DemoWebApp on {host}:{port}")
        self.app.run(host=host, port=port, debug=debug)


def create_app():
    """Factory function to create Flask app."""
    demo_app = DemoWebApp()
    return demo_app.app


if __name__ == '__main__':
    app = DemoWebApp()
    app.run(debug=True)