"""Command line interface for AI Context Failure Simulator."""

import asyncio
import click
import json
import logging
from pathlib import Path
from typing import Optional, List, Dict, Any
import sys

from .config import setup_logging, get_settings, CredentialsManager
from .core import ScenarioManager, AgentSimulator, AIContextFailureSimulator
from .core.models import ModelConfig, ScenarioType
from .web.app import create_app


@click.group()
@click.option('--debug', is_flag=True, help='Enable debug logging')
@click.option('--log-file', type=str, help='Log file path')
@click.option('--credentials', type=str, help='Path to credentials file')
@click.pass_context
def cli(ctx, debug: bool, log_file: Optional[str], credentials: Optional[str]):
    """AI Context Failure Simulator CLI."""
    # Ensure context object exists
    ctx.ensure_object(dict)
    
    # Set up logging
    log_level = "DEBUG" if debug else "INFO"
    setup_logging(level=log_level, log_file=log_file)
    
    # Store credentials path in context
    ctx.obj['credentials_path'] = credentials
    
    logger = logging.getLogger(__name__)
    logger.info("AI Context Failure Simulator CLI started")


@cli.command()
@click.pass_context
def validate_config(ctx):
    """Validate configuration and credentials."""
    try:
        # Load settings
        settings = get_settings()
        click.echo(f"[OK] Settings loaded from: {settings.project_root}")
        
        # Load and validate credentials
        credentials_path = ctx.obj.get('credentials_path')
        creds_manager = CredentialsManager(credentials_path)
        validation_results = creds_manager.validate_credentials()
        
        click.echo("\nCredentials validation:")
        for service, is_valid in validation_results.items():
            status = "[OK]" if is_valid else "[FAIL]"
            click.echo(f"  {status} {service}")
        
        # Check directories
        click.echo(f"\nDirectories:")
        click.echo(f"  [OK] Scenarios: {settings.scenarios_path}")
        click.echo(f"  [OK] Results: {settings.results_path}")
        click.echo(f"  [OK] Logs: {settings.logs_path}")
        
        # Test integration
        async def _test_integration():
            simulator = AIContextFailureSimulator()
            return await simulator.health_check()
        
        health = asyncio.run(_test_integration())
        
        click.echo(f"\nSystem Health:")
        click.echo(f"  Overall Status: {health['overall_status']}")
        click.echo(f"  LLM Providers: {len([p for p, status in health['llm_providers'].items() if status])}/{len(health['llm_providers'])}")
        click.echo(f"  MLflow: {'[OK]' if health['mlflow_interface'] else '[FAIL]'}")
        click.echo(f"  Vector DB: {'[OK]' if health['vector_db_interface'] else '[FAIL]'}")
        
        click.echo("\n[OK] Configuration validation complete")
        
    except Exception as e:
        click.echo(f"[FAIL] Configuration validation failed: {e}", err=True)
        raise click.Abort()


@cli.command()
@click.option('--scenario-type', type=click.Choice(['signal_drowning', 'conflicting_information', 'pattern_pollution']), 
              required=True, help='Type of scenario to create')
@click.option('--name', required=True, help='Scenario name')
@click.option('--description', required=True, help='Scenario description')
@click.option('--base-context', help='Base context for the scenario')
@click.option('--instructions', multiple=True, help='Critical instructions (can be specified multiple times)')
@click.option('--noise-ratio', type=float, default=0.5, help='Noise ratio (0.0-1.0)')
@click.option('--domain', default='general', help='Domain classification')
@click.pass_context
def create_scenario(ctx, scenario_type: str, name: str, description: str, 
                   base_context: Optional[str], instructions: tuple, 
                   noise_ratio: float, domain: str):
    """Create a new test scenario."""
    async def _create():
        simulator = AIContextFailureSimulator()
        
        # Use default context if not provided
        context_text = base_context
        if not context_text:
            context_text = f"This is a {scenario_type} scenario for testing AI context management."
        
        # Use default instructions if not provided
        instruction_list = list(instructions)
        if not instruction_list:
            instruction_list = ["Follow the main instruction carefully."]
        
        config = {
            'name': name,
            'description': description,
            'type': scenario_type,
            'base_context': context_text,
            'critical_instructions': instruction_list,
            'noise_config': {
                'ratio': noise_ratio,
                'types': ['logs', 'documentation', 'conversations'],
                'realism': 'medium'
            },
            'success_criteria': {
                'target_accuracy': 0.8,
                'required_instruction_following': True
            },
            'domain': domain
        }
        
        scenario = await simulator.create_scenario(config)
        click.echo(f"[OK] Created scenario: {scenario.id}")
        click.echo(f"  Name: {scenario.name}")
        click.echo(f"  Type: {scenario.type}")
        click.echo(f"  Noise ratio: {scenario.noise_config.ratio}")
        click.echo(f"  Instructions: {len(scenario.critical_instructions)}")
    
    asyncio.run(_create())


@cli.command()
def list_scenarios():
    """List all available scenarios."""
    async def _list():
        simulator = AIContextFailureSimulator()
        scenarios = await simulator.list_scenarios()
        
        if not scenarios:
            click.echo("No scenarios found.")
            return
        
        click.echo(f"Found {len(scenarios)} scenarios:\n")
        for scenario in scenarios:
            click.echo(f"ID: {scenario.id}")
            click.echo(f"  Name: {scenario.name}")
            click.echo(f"  Type: {scenario.type.value}")
            click.echo(f"  Domain: {scenario.domain}")
            click.echo(f"  Created: {scenario.created_at}")
            click.echo()
    
    asyncio.run(_list())


@cli.command()
@click.argument('scenario_id')
@click.option('--model-provider', default='openai', help='LLM provider')
@click.option('--model-name', default='gpt-3.5-turbo', help='Model name')
@click.option('--iterations', default=1, help='Number of iterations')
@click.option('--temperature', default=0.7, help='Model temperature')
@click.option('--max-tokens', default=1000, help='Maximum tokens')
@click.option('--log-mlflow', is_flag=True, help='Log results to MLflow')
def run_scenario(scenario_id: str, model_provider: str, model_name: str, 
                iterations: int, temperature: float, max_tokens: int, log_mlflow: bool):
    """Run a scenario simulation."""
    async def _run():
        simulator = AIContextFailureSimulator()
        
        # Check if provider is available
        available_providers = simulator.get_available_providers()
        if model_provider not in available_providers:
            click.echo(f"[FAIL] Provider '{model_provider}' not available. Available: {available_providers}", err=True)
            return
        
        # Configure model
        model = ModelConfig(
            provider=model_provider,
            model_name=model_name,
            temperature=temperature,
            max_tokens=max_tokens
        )
        
        # Run simulation
        click.echo(f"Running scenario {scenario_id} with {model_provider}:{model_name}...")
        result = await simulator.run_scenario(scenario_id, model, iterations, log_mlflow)
        
        # Display results
        click.echo(f"\n[OK] Simulation completed")
        click.echo(f"  Scenario: {result.scenario_id}")
        click.echo(f"  Model: {model.provider}:{model.model_name}")
        click.echo(f"  Iterations: {len(result.agent_responses)}")
        click.echo(f"  Success rate: {result.performance.task_success_rate:.2%}")
        click.echo(f"  Instruction following: {result.performance.instruction_following_rate:.2%}")
        click.echo(f"  Response quality: {result.performance.response_quality:.1f}/10")
        click.echo(f"  Avg latency: {result.performance.latency_ms}ms")
        click.echo(f"  Cost per task: ${result.performance.cost_per_task:.4f}")
        click.echo(f"  Execution time: {result.execution_time_ms}ms")
        
        if result.failure_analysis.failure_categories:
            click.echo(f"  Failure categories: {', '.join(result.failure_analysis.failure_categories)}")
    
    asyncio.run(_run())


@cli.command()
@click.argument('scenario_id')
@click.option('--models', multiple=True, help='Models in format provider:model_name (can be specified multiple times)')
@click.option('--iterations', default=1, help='Number of iterations per model')
@click.option('--temperature', default=0.7, help='Model temperature')
@click.option('--log-mlflow', is_flag=True, help='Log results to MLflow')
def compare_models(scenario_id: str, models: tuple, iterations: int, temperature: float, log_mlflow: bool):
    """Compare multiple models on a scenario."""
    async def _compare():
        simulator = AIContextFailureSimulator()
        
        # Parse model configurations
        model_configs = []
        available_providers = simulator.get_available_providers()
        
        for model_spec in models:
            if ':' not in model_spec:
                click.echo(f"[FAIL] Invalid model format: {model_spec}. Use provider:model_name", err=True)
                return
            
            provider, model_name = model_spec.split(':', 1)
            if provider not in available_providers:
                click.echo(f"[FAIL] Provider '{provider}' not available. Available: {available_providers}", err=True)
                return
            
            model_configs.append(ModelConfig(
                provider=provider,
                model_name=model_name,
                temperature=temperature
            ))
        
        if not model_configs:
            click.echo("[FAIL] No valid models specified. Use --models provider:model_name", err=True)
            return
        
        # Run comparison
        click.echo(f"Comparing {len(model_configs)} models on scenario {scenario_id}...")
        comparison = await simulator.run_comparison(scenario_id, model_configs, iterations, log_mlflow)
        
        # Display results
        click.echo(f"\n[OK] Comparison completed")
        click.echo(f"  Scenario: {comparison.scenario_id}")
        click.echo(f"  Models compared: {len(comparison.results)}")
        click.echo(f"  Best performing: {comparison.best_performing_model}")
        
        click.echo(f"\nDetailed Results:")
        for result in comparison.results:
            model_name = f"{result.model_config_used.provider}:{result.model_config_used.model_name}"
            click.echo(f"  {model_name}:")
            click.echo(f"    Success rate: {result.performance.task_success_rate:.2%}")
            click.echo(f"    Response quality: {result.performance.response_quality:.1f}/10")
            click.echo(f"    Avg latency: {result.performance.latency_ms}ms")
            click.echo(f"    Cost per task: ${result.performance.cost_per_task:.4f}")
    
    asyncio.run(_compare())


@cli.command()
@click.argument('scenario_id')
@click.option('--baseline-model', default='openai:gpt-3.5-turbo', help='Baseline model (provider:model_name)')
@click.option('--advanced-model', default='openai:gpt-4', help='Advanced model (provider:model_name)')
@click.option('--iterations', default=5, help='Number of iterations per condition')
@click.option('--output', type=click.Path(), help='Output file for detailed report')
def analyze_context_vs_model(scenario_id: str, baseline_model: str, advanced_model: str, 
                           iterations: int, output: Optional[str]):
    """Analyze context quality vs model upgrade performance."""
    async def _analyze():
        simulator = AIContextFailureSimulator()
        
        # Parse model configurations
        def parse_model(model_spec: str) -> ModelConfig:
            if ':' not in model_spec:
                raise ValueError(f"Invalid model format: {model_spec}. Use provider:model_name")
            provider, model_name = model_spec.split(':', 1)
            return ModelConfig(provider=provider, model_name=model_name, temperature=0.7)
        
        try:
            baseline = parse_model(baseline_model)
            advanced = parse_model(advanced_model)
        except ValueError as e:
            click.echo(f"[FAIL] {e}", err=True)
            return
        
        # Check provider availability
        available_providers = simulator.get_available_providers()
        for model in [baseline, advanced]:
            if model.provider not in available_providers:
                click.echo(f"[FAIL] Provider '{model.provider}' not available. Available: {available_providers}", err=True)
                return
        
        # Run analysis
        click.echo(f"Analyzing context vs model performance for scenario {scenario_id}...")
        click.echo(f"  Baseline model: {baseline_model}")
        click.echo(f"  Advanced model: {advanced_model}")
        click.echo(f"  Iterations per condition: {iterations}")
        
        analysis = await simulator.run_context_vs_model_analysis(
            scenario_id, baseline, advanced, iterations
        )
        
        # Display summary
        click.echo(f"\n[OK] Analysis completed")
        
        if analysis.get("context_vs_model_analysis", {}).get("applicable"):
            context_vs_model = analysis["context_vs_model_analysis"]
            click.echo(f"  Context improvement: {context_vs_model.get('context_improvement', 0):.2%}")
            click.echo(f"  Model improvement: {context_vs_model.get('model_improvement', 0):.2%}")
            click.echo(f"  More effective strategy: {context_vs_model.get('more_effective_strategy', 'unknown')}")
            click.echo(f"  Cost effectiveness winner: {context_vs_model.get('cost_effectiveness_winner', 'unknown')}")
        
        # Show recommendations
        recommendations = analysis.get("improvement_recommendations", [])
        if recommendations:
            click.echo(f"\nRecommendations:")
            for i, rec in enumerate(recommendations, 1):
                click.echo(f"  {i}. {rec}")
        
        # Save detailed report if requested
        if output:
            report = analysis.get("report", "No report generated")
            with open(output, 'w') as f:
                f.write(report)
            click.echo(f"\n[OK] Detailed report saved to: {output}")
    
    asyncio.run(_analyze())


@cli.command()
@click.option('--config-file', type=click.Path(exists=True), required=True, help='Batch configuration JSON file')
@click.option('--parallel', default=1, help='Number of parallel executions')
@click.option('--output-dir', type=click.Path(), help='Output directory for results')
def batch_run(config_file: str, parallel: int, output_dir: Optional[str]):
    """Run batch experiments from configuration file."""
    async def _batch_run():
        # Load batch configuration
        try:
            with open(config_file, 'r') as f:
                batch_config = json.load(f)
        except Exception as e:
            click.echo(f"[FAIL] Failed to load batch configuration: {e}", err=True)
            return
        
        simulator = AIContextFailureSimulator()
        
        # Validate configuration
        experiments = batch_config.get('experiments', [])
        if not experiments:
            click.echo("[FAIL] No experiments found in configuration", err=True)
            return
        
        click.echo(f"Running {len(experiments)} experiments with {parallel} parallel workers...")
        
        # Create output directory if specified
        if output_dir:
            Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        # Run experiments
        results = []
        semaphore = asyncio.Semaphore(parallel)
        
        async def run_experiment(exp_config: Dict[str, Any]) -> Dict[str, Any]:
            async with semaphore:
                try:
                    scenario_id = exp_config['scenario_id']
                    model_config = ModelConfig(**exp_config['model'])
                    iterations = exp_config.get('iterations', 1)
                    
                    result = await simulator.run_scenario(scenario_id, model_config, iterations)
                    
                    return {
                        'experiment': exp_config,
                        'result': result.model_dump(),
                        'status': 'success'
                    }
                except Exception as e:
                    return {
                        'experiment': exp_config,
                        'error': str(e),
                        'status': 'failed'
                    }
        
        # Execute all experiments
        tasks = [run_experiment(exp) for exp in experiments]
        results = await asyncio.gather(*tasks)
        
        # Report results
        successful = sum(1 for r in results if r['status'] == 'success')
        failed = len(results) - successful
        
        click.echo(f"\n[OK] Batch execution completed")
        click.echo(f"  Successful: {successful}")
        click.echo(f"  Failed: {failed}")
        
        # Save results if output directory specified
        if output_dir:
            results_file = Path(output_dir) / 'batch_results.json'
            with open(results_file, 'w') as f:
                json.dump(results, f, indent=2, default=str)
            click.echo(f"  Results saved to: {results_file}")
        
        # Show failed experiments
        if failed > 0:
            click.echo(f"\nFailed experiments:")
            for result in results:
                if result['status'] == 'failed':
                    exp = result['experiment']
                    click.echo(f"  - {exp.get('name', 'Unnamed')}: {result['error']}")
    
    asyncio.run(_batch_run())


@cli.command()
@click.option('--host', default='0.0.0.0', help='Host to bind to')
@click.option('--port', default=8080, help='Port to bind to')
@click.option('--debug', is_flag=True, help='Enable debug mode')
def demo(host: str, port: int, debug: bool):
    """Start the demonstration web interface."""
    click.echo(f"Starting demonstration interface at http://{host}:{port}")
    
    try:
        # Create Flask app
        app = create_app()
        
        # Run the app
        app.run(host=host, port=port, debug=debug)
        
    except Exception as e:
        click.echo(f"[FAIL] Failed to start demonstration interface: {e}", err=True)
        sys.exit(1)


@cli.command()
@click.option('--host', default='0.0.0.0', help='Host to bind to')
@click.option('--port', default=8080, help='Port to bind to')
@click.option('--debug', is_flag=True, help='Enable debug mode')
def web(host: str, port: int, debug: bool):
    """Start the web interface (alias for demo)."""
    # This is an alias for the demo command
    ctx = click.get_current_context()
    ctx.invoke(demo, host=host, port=port, debug=debug)


@cli.command()
@click.option('--days', default=30, help='Number of days to analyze')
@click.option('--provider', help='Filter by provider')
@click.option('--experiment-id', help='Filter by experiment ID')
@click.option('--format', type=click.Choice(['table', 'json']), default='table', help='Output format')
def usage_report(days: int, provider: Optional[str], experiment_id: Optional[str], format: str):
    """Generate comprehensive usage report."""
    from .integrations.usage_tracker import get_usage_tracker, LLMProvider
    from datetime import datetime, timedelta
    import json
    
    tracker = get_usage_tracker()
    
    # Set time range
    end_time = datetime.now()
    start_time = end_time - timedelta(days=days)
    
    # Convert provider string to enum if provided
    provider_enum = None
    if provider:
        try:
            provider_enum = LLMProvider(provider.lower())
        except ValueError:
            click.echo(f"[FAIL] Invalid provider: {provider}. Available: {[p.value for p in LLMProvider]}", err=True)
            return
    
    # Generate report
    report = tracker.generate_usage_report(
        start_time=start_time,
        end_time=end_time,
        include_recommendations=True
    )
    
    if format == 'json':
        click.echo(json.dumps(report, indent=2, default=str))
        return
    
    # Display formatted report
    click.echo(f"Usage Report ({days} days)")
    click.echo("=" * 50)
    
    # Summary
    summary = report['summary']
    click.echo(f"Total Requests: {summary['total_requests']:,}")
    click.echo(f"Total Tokens: {summary['total_tokens']:,}")
    click.echo(f"Total Cost: ${summary['total_cost']:.4f}")
    click.echo(f"Average Latency: {summary['average_latency_ms']:.0f}ms")
    click.echo(f"Success Rate: {summary['success_rate']:.1%}")
    click.echo(f"Error Rate: {summary['error_rate']:.1%}")
    
    # Cost analysis
    cost_analysis = report['cost_analysis']
    click.echo(f"\nCost Analysis:")
    click.echo(f"Projected Monthly Cost: ${cost_analysis['projected_monthly_cost']:.2f}")
    
    if cost_analysis['cost_by_provider']:
        click.echo(f"\nCost by Provider:")
        for provider_name, cost in cost_analysis['cost_by_provider'].items():
            click.echo(f"  {provider_name}: ${cost:.4f}")
    
    if cost_analysis['cost_efficiency_ranking']:
        click.echo(f"\nMost Cost-Efficient Models:")
        for i, (model, cost_per_token) in enumerate(cost_analysis['cost_efficiency_ranking'][:5], 1):
            click.echo(f"  {i}. {model}: ${cost_per_token:.6f}/token")
    
    # Performance analysis
    perf_analysis = report['performance_analysis']
    if perf_analysis['average_latency_by_provider']:
        click.echo(f"\nAverage Latency by Provider:")
        for provider_name, latency in perf_analysis['average_latency_by_provider'].items():
            click.echo(f"  {provider_name}: {latency:.0f}ms")
    
    if perf_analysis['error_rates']:
        click.echo(f"\nError Rates:")
        for provider_name, error_rate in perf_analysis['error_rates'].items():
            if error_rate > 0:
                click.echo(f"  {provider_name}: {error_rate:.1%}")
    
    # Recommendations
    recommendations = report.get('recommendations', [])
    if recommendations:
        click.echo(f"\nRecommendations:")
        for i, rec in enumerate(recommendations, 1):
            priority = rec.get('priority', 'medium').upper()
            click.echo(f"  {i}. [{priority}] {rec['description']}")
            if 'potential_savings' in rec:
                click.echo(f"     Potential savings: ${rec['potential_savings']:.4f}")


@cli.command()
@click.option('--days', default=7, help='Number of days to analyze')
@click.option('--output', type=click.Path(), help='Output file path')
@click.option('--format', type=click.Choice(['json', 'csv']), default='json', help='Export format')
def export_usage(days: int, output: Optional[str], format: str):
    """Export usage data."""
    from .integrations.usage_tracker import get_usage_tracker
    from datetime import datetime, timedelta
    
    tracker = get_usage_tracker()
    
    # Set time range
    end_time = datetime.now()
    start_time = end_time - timedelta(days=days)
    
    # Export data
    data = tracker.export_usage_data(start_time, end_time, format)
    
    if output:
        with open(output, 'w') as f:
            f.write(data)
        click.echo(f"[OK] Usage data exported to: {output}")
    else:
        click.echo(data)


@cli.command()
@click.option('--days', default=90, help='Days of data to keep')
@click.option('--confirm', is_flag=True, help='Confirm deletion without prompt')
def cleanup_usage(days: int, confirm: bool):
    """Clean up old usage data."""
    from .integrations.usage_tracker import get_usage_tracker
    
    tracker = get_usage_tracker()
    
    if not confirm:
        click.confirm(f'This will delete usage data older than {days} days. Continue?', abort=True)
    
    removed_count = tracker.clear_old_data(days)
    click.echo(f"[OK] Removed {removed_count} old usage records")


@cli.command()
@click.option('--experiment-id', help='Experiment ID to analyze')
@click.option('--days', default=30, help='Number of days to analyze')
def cost_analysis(experiment_id: Optional[str], days: int):
    """Detailed cost analysis."""
    from .integrations.usage_tracker import get_usage_tracker
    from datetime import datetime, timedelta
    
    tracker = get_usage_tracker()
    
    # Set time range
    end_time = datetime.now()
    start_time = end_time - timedelta(days=days)
    
    # Get cost analysis
    analysis = tracker.get_cost_analysis(start_time, end_time)
    
    click.echo(f"Cost Analysis ({days} days)")
    click.echo("=" * 40)
    
    click.echo(f"Total Cost: ${analysis.total_cost:.4f}")
    click.echo(f"Projected Monthly: ${analysis.projected_monthly_cost:.2f}")
    
    if analysis.cost_by_provider:
        click.echo(f"\nCost by Provider:")
        for provider, cost in analysis.cost_by_provider.items():
            percentage = (cost / analysis.total_cost * 100) if analysis.total_cost > 0 else 0
            click.echo(f"  {provider}: ${cost:.4f} ({percentage:.1f}%)")
    
    if analysis.cost_by_model:
        click.echo(f"\nTop 5 Most Expensive Models:")
        sorted_models = sorted(analysis.cost_by_model.items(), key=lambda x: x[1], reverse=True)
        for model, cost in sorted_models[:5]:
            percentage = (cost / analysis.total_cost * 100) if analysis.total_cost > 0 else 0
            click.echo(f"  {model}: ${cost:.4f} ({percentage:.1f}%)")
    
    if analysis.cost_efficiency_ranking:
        click.echo(f"\nMost Cost-Efficient Models:")
        for i, (model, cost_per_token) in enumerate(analysis.cost_efficiency_ranking[:5], 1):
            click.echo(f"  {i}. {model}: ${cost_per_token:.6f}/token")
    
    if analysis.cost_savings_opportunities:
        click.echo(f"\nCost Savings Opportunities:")
        for i, opportunity in enumerate(analysis.cost_savings_opportunities, 1):
            click.echo(f"  {i}. {opportunity['description']}")
            click.echo(f"     Potential savings: ${opportunity['potential_savings']:.4f}")
    
    if experiment_id:
        exp_costs = tracker.get_cost_by_experiment(experiment_id)
        if exp_costs:
            click.echo(f"\nExperiment {experiment_id} Costs:")
            total_exp_cost = sum(exp_costs.values())
            click.echo(f"  Total: ${total_exp_cost:.4f}")
            for run_id, cost in exp_costs.items():
                click.echo(f"  Run {run_id}: ${cost:.4f}")


@cli.command()
def usage_stats():
    """Display usage statistics."""
    from .integrations.usage_tracker import get_usage_tracker
    from datetime import datetime, timedelta
    
    tracker = get_usage_tracker()
    
    # Get summary for last 24 hours
    end_time = datetime.now()
    start_time = end_time - timedelta(hours=24)
    
    summary = tracker.get_usage_summary(start_time, end_time)
    
    click.echo("Usage Statistics (Last 24 Hours)")
    click.echo("=" * 40)
    
    click.echo(f"Total Requests: {summary.total_requests:,}")
    click.echo(f"Total Tokens: {summary.total_tokens:,}")
    click.echo(f"Total Cost: ${summary.total_cost:.4f}")
    click.echo(f"Average Latency: {summary.average_latency_ms:.0f}ms")
    click.echo(f"Errors: {summary.error_count}")
    click.echo(f"Rate Limits: {summary.rate_limit_count}")
    
    if summary.provider_breakdown:
        click.echo(f"\nBy Provider:")
        for provider, stats in summary.provider_breakdown.items():
            click.echo(f"  {provider}:")
            click.echo(f"    Requests: {stats['requests']:,}")
            click.echo(f"    Cost: ${stats['cost']:.4f}")
            click.echo(f"    Avg Latency: {stats['average_latency_ms']:.0f}ms")
            if stats.get('errors', 0) > 0:
                click.echo(f"    Errors: {stats['errors']} ({stats.get('error_rate', 0):.1%})")
    
    # Show daily usage for last 7 days
    daily_usage = tracker.get_daily_usage(7)
    if daily_usage:
        click.echo(f"\nDaily Usage (Last 7 Days):")
        for day in daily_usage[-7:]:
            click.echo(f"  {day['date']}: {day['requests']} requests, ${day['cost']:.4f}")


@cli.command()
@click.option('--days', default=7, help='Number of days to analyze')
def performance_analysis(days: int):
    """Detailed performance analysis."""
    from .integrations.usage_tracker import get_usage_tracker
    from datetime import datetime, timedelta
    
    tracker = get_usage_tracker()
    
    # Set time range
    end_time = datetime.now()
    start_time = end_time - timedelta(days=days)
    
    # Get performance analysis
    analysis = tracker.get_performance_analysis(start_time, end_time)
    
    click.echo(f"Performance Analysis ({days} days)")
    click.echo("=" * 40)
    
    if analysis.average_latency_by_provider:
        click.echo(f"Average Latency by Provider:")
        for provider, latency in analysis.average_latency_by_provider.items():
            click.echo(f"  {provider}: {latency:.0f}ms")
    
    if analysis.latency_percentiles:
        click.echo(f"\nLatency Percentiles:")
        for provider, percentiles in analysis.latency_percentiles.items():
            click.echo(f"  {provider}:")
            click.echo(f"    P50: {percentiles['p50']:.0f}ms")
            click.echo(f"    P95: {percentiles['p95']:.0f}ms")
            click.echo(f"    P99: {percentiles['p99']:.0f}ms")
    
    if analysis.throughput_analysis:
        click.echo(f"\nThroughput (requests/minute):")
        for provider, rpm in analysis.throughput_analysis.items():
            click.echo(f"  {provider}: {rpm:.1f} RPM")
    
    if analysis.error_rates:
        click.echo(f"\nError Rates:")
        for provider, error_rate in analysis.error_rates.items():
            if error_rate > 0:
                click.echo(f"  {provider}: {error_rate:.1%}")
    
    if analysis.rate_limit_frequency:
        click.echo(f"\nRate Limit Hits:")
        for provider, count in analysis.rate_limit_frequency.items():
            if count > 0:
                click.echo(f"  {provider}: {count} times")


@cli.command()
@click.argument('template_file', type=click.Path())
def create_batch_template(template_file: str):
    """Create a template batch configuration file."""
    template = {
        "description": "Batch experiment configuration template",
        "experiments": [
            {
                "name": "Signal Drowning - GPT-3.5",
                "scenario_id": "your-scenario-id-here",
                "model": {
                    "provider": "openai",
                    "model_name": "gpt-3.5-turbo",
                    "temperature": 0.7,
                    "max_tokens": 1000
                },
                "iterations": 3
            },
            {
                "name": "Signal Drowning - GPT-4",
                "scenario_id": "your-scenario-id-here",
                "model": {
                    "provider": "openai",
                    "model_name": "gpt-4",
                    "temperature": 0.7,
                    "max_tokens": 1000
                },
                "iterations": 3
            }
        ]
    }
    
    with open(template_file, 'w') as f:
        json.dump(template, f, indent=2)
    
    click.echo(f"[OK] Created batch template: {template_file}")
    click.echo("Edit the template file and run: ai-context-simulator batch-run --config-file {template_file}")


def main():
    """Main entry point for the CLI."""
    cli()


if __name__ == '__main__':
    main()