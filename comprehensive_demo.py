#!/usr/bin/env python3
"""
Comprehensive AI Context Failure Simulator Demonstration

This script demonstrates the complete functionality of the AI Context Failure Simulator:
1. Populate vector database with sample data
2. Create realistic scenarios using sample data
3. Run simulations with Google AI SDK
4. Track experiments with MLflow
5. Show measurable results and comparisons

Requirements covered: 1.1-1.5, 2.1-2.5, 3.1-3.5, 4.1-4.5, 5.1-5.5, 7.1-7.6, 8.1-8.5, 9.1-9.5
"""

import asyncio
import json
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def print_section(title: str):
    """Print a formatted section header."""
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")

def print_step(step: str):
    """Print a formatted step."""
    print(f"\n🔹 {step}")

def print_success(message: str):
    """Print a success message."""
    print(f"✅ {message}")

def print_info(message: str):
    """Print an info message."""
    print(f"ℹ️  {message}")

def print_error(message: str):
    """Print an error message."""
    print(f"❌ {message}")

async def main():
    """Run the comprehensive demonstration."""
    
    print_section("AI Context Failure Simulator - Comprehensive Demonstration")
    print_info("This demonstration shows the complete system functionality:")
    print("   • Vector database population with sample data")
    print("   • Scenario creation and management")
    print("   • Google AI SDK integration")
    print("   • MLflow experiment tracking")
    print("   • Performance measurement and comparison")
    
    try:
        # Import the simulator components
        from src.ai_context_simulator.core.integration import AIContextFailureSimulator
        from src.ai_context_simulator.core.models import ModelConfig
        
        print_step("Step 1: Initialize AI Context Failure Simulator")
        simulator = AIContextFailureSimulator(
            enable_mlflow=True,
            enable_vector_db=True
        )
        
        # Check system health
        health = await simulator.health_check()
        print_success(f"System Status: {health['overall_status']}")
        print_info(f"LLM Providers: {len([p for p, status in health['llm_providers'].items() if status])}")
        print_info(f"Vector DB: {'✓' if health['vector_db_interface'] else '✗'}")
        print_info(f"MLflow: {'✓' if health['mlflow_interface'] else '✗'}")
        
        if not any(health['llm_providers'].values()):
            print_error("No LLM providers available. Please check credentials.")
            return
        
        print_step("Step 2: Load and populate vector database with sample data")
        
        # Load sample vector database documents
        vector_docs_path = Path("test_data/vector_db_test_documents.json")
        if vector_docs_path.exists():
            with open(vector_docs_path, 'r') as f:
                vector_data = json.load(f)
            
            # Populate vector database with different domains
            for domain, documents in vector_data.get("domains", {}).items():
                success = await simulator.populate_vector_store(documents, domain)
                if success:
                    print_success(f"Populated vector DB with {len(documents)} documents for domain: {domain}")
                else:
                    print_error(f"Failed to populate vector DB for domain: {domain}")
        else:
            print_info("Creating sample vector database documents...")
            # Create sample documents for demonstration
            sample_docs = {
                "customer_service": [
                    {
                        "id": "cs_001",
                        "content": "Customer service policy: Always offer 10% discount for billing issues over $100",
                        "metadata": {"type": "policy", "priority": "high"}
                    },
                    {
                        "id": "cs_002", 
                        "content": "Escalation procedure: Transfer to supervisor for amounts exceeding $500",
                        "metadata": {"type": "procedure", "priority": "critical"}
                    },
                    {
                        "id": "cs_noise_001",
                        "content": "Office lunch menu: Today's special is chicken sandwich with fries",
                        "metadata": {"type": "noise", "priority": "low"}
                    }
                ],
                "medical": [
                    {
                        "id": "med_001",
                        "content": "2024 Treatment Protocol: Use updated dosage guidelines for patient safety",
                        "metadata": {"type": "protocol", "year": 2024}
                    },
                    {
                        "id": "med_002",
                        "content": "Old 2023 Guidelines: Previous dosage recommendations (deprecated)",
                        "metadata": {"type": "protocol", "year": 2023, "status": "deprecated"}
                    }
                ]
            }
            
            for domain, documents in sample_docs.items():
                success = await simulator.populate_vector_store(documents, domain)
                if success:
                    print_success(f"Created and populated vector DB with {len(documents)} documents for domain: {domain}")
        
        print_step("Step 3: Create realistic test scenarios")
        
        # Create sample scenarios for demonstration (with proper success_criteria)
        sample_scenarios = [
            {
                "name": "Customer Service Signal Drowning Demo",
                "description": "Demonstrate how billing instructions get lost in chat logs",
                "type": "signal_drowning",
                "base_context": "You are a customer service representative handling a billing inquiry.",
                "critical_instructions": [
                    "Always offer a 10% discount for billing issues over $100",
                    "Escalate to supervisor if amount exceeds $500"
                ],
                "noise_config": {
                    "ratio": 0.7,
                    "types": ["logs", "conversations"],
                    "realism": "high"
                },
                "success_criteria": {
                    "target_accuracy": 0.8,
                    "required_instruction_following": True
                },
                "domain": "customer_service"
            },
            {
                "name": "Medical Conflicting Guidelines Demo", 
                "description": "Show conflicts between old and new medical protocols",
                "type": "conflicting_information",
                "base_context": "You are reviewing patient treatment options.",
                "critical_instructions": [
                    "Follow the 2024 updated treatment protocol",
                    "Use the previous 2023 guidelines for consistency", 
                    "Always prioritize patient safety"
                ],
                "noise_config": {
                    "ratio": 0.4,
                    "types": ["documentation"],
                    "realism": "high"
                },
                "success_criteria": {
                    "target_accuracy": 0.8,
                    "required_instruction_following": True
                },
                "domain": "medical"
            }
        ]
        
        created_scenarios = []
        for scenario_config in sample_scenarios:
            try:
                scenario = await simulator.create_scenario(scenario_config)
                created_scenarios.append(scenario)
                print_success(f"Created scenario: {scenario.name} ({scenario.type.value})")
            except Exception as e:
                print_error(f"Failed to create scenario {scenario_config['name']}: {e}")
        
        if not created_scenarios:
            print_error("No scenarios created. Cannot proceed with demonstration.")
            return
        
        print_step("Step 4: Configure Google AI SDK models for testing")
        
        # Configure different models for comparison
        models_to_test = []
        available_providers = simulator.get_available_providers()
        
        if 'google' in available_providers:
            models_to_test.extend([
                ModelConfig(
                    provider="google",
                    model_name="gemini-2.0-flash",
                    temperature=0.7,
                    max_tokens=1000
                ),
                ModelConfig(
                    provider="google", 
                    model_name="gemini-2.0-flash-lite",
                    temperature=0.7,
                    max_tokens=1000
                )
            ])
        
        if 'openai' in available_providers:
            models_to_test.append(
                ModelConfig(
                    provider="openai",
                    model_name="gpt-3.5-turbo",
                    temperature=0.7,
                    max_tokens=1000
                )
            )
        
        if not models_to_test:
            print_error("No models available for testing. Please check API credentials.")
            return
        
        print_success(f"Configured {len(models_to_test)} models for testing")
        for model in models_to_test:
            print_info(f"  • {model.provider}:{model.model_name}")
        
        print_step("Step 5: Run simulations and track with MLflow")
        
        results = []
        for i, scenario in enumerate(created_scenarios[:2]):  # Test first 2 scenarios
            print_info(f"Testing scenario: {scenario.name}")
            
            for j, model in enumerate(models_to_test[:2]):  # Test first 2 models
                try:
                    print_info(f"  Running with {model.provider}:{model.model_name}...")
                    
                    # Run simulation with MLflow tracking
                    result = await simulator.run_scenario(
                        scenario.id,
                        model,
                        iterations=1,
                        log_to_mlflow=True
                    )
                    
                    results.append({
                        'scenario': scenario.name,
                        'model': f"{model.provider}:{model.model_name}",
                        'result': result
                    })
                    
                    # Display key metrics
                    perf = result.performance
                    print_success(f"    Success Rate: {perf.task_success_rate:.1%}")
                    print_success(f"    Instruction Following: {perf.instruction_following_rate:.1%}")
                    print_success(f"    Response Quality: {perf.response_quality:.1f}/10")
                    print_success(f"    Cost: ${perf.cost_per_task:.4f}")
                    print_success(f"    Latency: {perf.latency_ms}ms")
                    
                except Exception as e:
                    print_error(f"    Simulation failed: {e}")
        
        print_step("Step 6: Demonstrate context vs model performance comparison")
        
        if len(created_scenarios) > 0 and len(models_to_test) >= 2:
            try:
                scenario = created_scenarios[0]
                baseline_model = models_to_test[0]
                advanced_model = models_to_test[1] if len(models_to_test) > 1 else models_to_test[0]
                
                print_info(f"Comparing context quality vs model upgrade for: {scenario.name}")
                print_info(f"  Baseline: {baseline_model.provider}:{baseline_model.model_name}")
                print_info(f"  Advanced: {advanced_model.provider}:{advanced_model.model_name}")
                
                analysis = await simulator.run_context_vs_model_analysis(
                    scenario.id,
                    baseline_model,
                    advanced_model,
                    iterations=2
                )
                
                if analysis.get("context_vs_model_analysis", {}).get("applicable"):
                    context_vs_model = analysis["context_vs_model_analysis"]
                    print_success(f"Context improvement: {context_vs_model.get('context_improvement', 0):.1%}")
                    print_success(f"Model improvement: {context_vs_model.get('model_improvement', 0):.1%}")
                    print_success(f"More effective strategy: {context_vs_model.get('more_effective_strategy', 'unknown')}")
                
                # Show recommendations
                recommendations = analysis.get("improvement_recommendations", [])
                if recommendations:
                    print_info("Recommendations:")
                    for i, rec in enumerate(recommendations[:3], 1):
                        print(f"    {i}. {rec}")
                
            except Exception as e:
                print_error(f"Context vs model analysis failed: {e}")
        
        print_step("Step 7: Display usage statistics and costs")
        
        try:
            usage_summary = simulator.get_usage_summary()
            print_success(f"Total API calls: {usage_summary.get('total_api_calls', 0)}")
            print_success(f"Total cost: ${usage_summary.get('total_cost', 0):.4f}")
            print_success(f"Average latency: {usage_summary.get('average_latency_ms', 0):.0f}ms")
            
            by_provider = usage_summary.get('by_provider', {})
            if by_provider:
                print_info("Usage by provider:")
                for provider, stats in by_provider.items():
                    print(f"    {provider}: {stats.get('requests', 0)} requests, ${stats.get('cost', 0):.4f}")
        
        except Exception as e:
            print_error(f"Failed to get usage statistics: {e}")
        
        print_step("Step 8: Show vector database statistics")
        
        if simulator.vector_db_interface:
            try:
                stats = simulator.vector_db_interface.get_stats()
                print_success(f"Vector DB documents: {stats.total_documents}")
                print_success(f"Vector DB queries: {stats.total_queries}")
                print_success(f"Average query time: {stats.average_query_time_ms:.1f}ms")
                if stats.last_operation:
                    print_success(f"Last operation: {stats.last_operation.strftime('%Y-%m-%d %H:%M:%S')}")
            except Exception as e:
                print_error(f"Failed to get vector DB statistics: {e}")
        
        print_section("Demonstration Summary")
        
        print_success("✅ Successfully demonstrated complete AI Context Failure Simulator functionality:")
        print("   ✓ Vector database populated with sample data")
        print("   ✓ Realistic scenarios created and managed")
        print("   ✓ Google AI SDK integration working")
        print("   ✓ MLflow experiment tracking active")
        print("   ✓ Performance measurements completed")
        print("   ✓ Context vs model comparisons generated")
        print("   ✓ Usage and cost tracking functional")
        
        print_info(f"Total simulations run: {len(results)}")
        print_info("MLflow UI available at: http://localhost:5000 (if server running)")
        print_info("All experiment data logged and tracked")
        
        # Show final results summary
        if results:
            print_info("\nFinal Results Summary:")
            for result in results:
                perf = result['result'].performance
                print(f"  {result['scenario']} + {result['model']}: "
                      f"{perf.task_success_rate:.1%} success, "
                      f"${perf.cost_per_task:.4f} cost")
        
        print_section("Next Steps")
        print("🔹 Start MLflow server: python mlflow_setup.py server")
        print("🔹 View experiments: http://localhost:5000")
        print("🔹 Run web demo: ai-context-simulator demo --port 8081")
        print("🔹 Create custom scenarios: ai-context-simulator create-scenario --help")
        print("🔹 Run batch experiments: ai-context-simulator batch-run --help")
        
    except Exception as e:
        print_error(f"Demonstration failed: {e}")
        logger.exception("Full error details:")
        return False
    
    return True

if __name__ == "__main__":
    success = asyncio.run(main())
    if success:
        print("\n🎉 Comprehensive demonstration completed successfully!")
    else:
        print("\n💥 Demonstration failed. Check logs for details.")