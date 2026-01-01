"""API usage tracking and cost management."""

import json
import logging
from typing import Dict, Any, List, Optional, Tuple
from datetime import datetime, timedelta
from dataclasses import dataclass, asdict
from pathlib import Path
import threading
from collections import defaultdict
import statistics

from .llm_interface import LLMProvider, UsageStats

logger = logging.getLogger(__name__)


@dataclass
class UsageRecord:
    """Individual usage record."""
    timestamp: datetime
    provider: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    cost: float
    latency_ms: int
    experiment_id: Optional[str] = None
    run_id: Optional[str] = None
    error_type: Optional[str] = None
    rate_limited: bool = False


@dataclass
class UsageSummary:
    """Usage summary for a time period."""
    start_time: datetime
    end_time: datetime
    total_requests: int
    total_tokens: int
    total_cost: float
    average_latency_ms: float
    provider_breakdown: Dict[str, Dict[str, Any]]
    model_breakdown: Dict[str, Dict[str, Any]]
    error_count: int
    rate_limit_count: int
    cost_efficiency: Dict[str, float]  # cost per token by provider/model
    performance_metrics: Dict[str, float]  # latency percentiles


@dataclass
class CostAnalysis:
    """Detailed cost analysis."""
    total_cost: float
    cost_by_provider: Dict[str, float]
    cost_by_model: Dict[str, float]
    cost_by_experiment: Dict[str, float]
    cost_trends: List[Dict[str, Any]]  # daily/hourly cost trends
    cost_efficiency_ranking: List[Tuple[str, float]]  # (model, cost_per_token)
    projected_monthly_cost: float
    cost_savings_opportunities: List[Dict[str, Any]]


@dataclass
class PerformanceAnalysis:
    """Performance analysis across experiments."""
    average_latency_by_provider: Dict[str, float]
    average_latency_by_model: Dict[str, float]
    latency_percentiles: Dict[str, Dict[str, float]]  # p50, p95, p99
    throughput_analysis: Dict[str, float]  # requests per minute
    error_rates: Dict[str, float]
    rate_limit_frequency: Dict[str, int]


class UsageTracker:
    """Tracks API usage across all providers."""
    
    def __init__(self, storage_path: Optional[str] = None):
        """Initialize usage tracker.
        
        Args:
            storage_path: Path to store usage data (JSON file)
        """
        self.storage_path = Path(storage_path) if storage_path else Path("data/usage_tracking.json")
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        
        self._records: List[UsageRecord] = []
        self._lock = threading.Lock()
        
        # Load existing data
        self._load_data()
    
    def record_usage(
        self,
        provider: LLMProvider,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        cost: float,
        latency_ms: int,
        experiment_id: Optional[str] = None,
        run_id: Optional[str] = None,
        error_type: Optional[str] = None,
        rate_limited: bool = False
    ) -> None:
        """Record API usage.
        
        Args:
            provider: LLM provider
            model: Model name
            prompt_tokens: Number of prompt tokens
            completion_tokens: Number of completion tokens
            cost: Cost in USD
            latency_ms: Response latency in milliseconds
            experiment_id: Optional MLflow experiment ID
            run_id: Optional MLflow run ID
            error_type: Optional error type if request failed
            rate_limited: Whether request was rate limited
        """
        record = UsageRecord(
            timestamp=datetime.now(),
            provider=provider.value,
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            cost=cost,
            latency_ms=latency_ms,
            experiment_id=experiment_id,
            run_id=run_id,
            error_type=error_type,
            rate_limited=rate_limited
        )
        
        with self._lock:
            self._records.append(record)
            
        # Periodically save data
        if len(self._records) % 10 == 0:
            self._save_data()
        
        logger.debug(f"Recorded usage: {provider.value}/{model} - {cost:.4f} USD")
    
    def record_error(
        self,
        provider: LLMProvider,
        model: str,
        error_type: str,
        experiment_id: Optional[str] = None,
        run_id: Optional[str] = None
    ) -> None:
        """Record API error.
        
        Args:
            provider: LLM provider
            model: Model name
            error_type: Type of error (e.g., 'rate_limit', 'auth_error', 'timeout')
            experiment_id: Optional MLflow experiment ID
            run_id: Optional MLflow run ID
        """
        self.record_usage(
            provider=provider,
            model=model,
            prompt_tokens=0,
            completion_tokens=0,
            cost=0.0,
            latency_ms=0,
            experiment_id=experiment_id,
            run_id=run_id,
            error_type=error_type,
            rate_limited=(error_type == 'rate_limit')
        )
    
    def get_usage_summary(
        self,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
        provider: Optional[LLMProvider] = None,
        experiment_id: Optional[str] = None
    ) -> UsageSummary:
        """Get usage summary for a time period.
        
        Args:
            start_time: Start of time period (default: 24 hours ago)
            end_time: End of time period (default: now)
            provider: Optional provider filter
            experiment_id: Optional experiment filter
            
        Returns:
            Usage summary
        """
        if end_time is None:
            end_time = datetime.now()
        if start_time is None:
            start_time = end_time - timedelta(hours=24)
        
        # Filter records
        filtered_records = []
        with self._lock:
            for record in self._records:
                if record.timestamp < start_time or record.timestamp > end_time:
                    continue
                if provider and record.provider != provider.value:
                    continue
                if experiment_id and record.experiment_id != experiment_id:
                    continue
                filtered_records.append(record)
        
        if not filtered_records:
            return UsageSummary(
                start_time=start_time,
                end_time=end_time,
                total_requests=0,
                total_tokens=0,
                total_cost=0.0,
                average_latency_ms=0.0,
                provider_breakdown={},
                model_breakdown={},
                error_count=0,
                rate_limit_count=0,
                cost_efficiency={},
                performance_metrics={}
            )
        
        # Separate successful and error records
        successful_records = [r for r in filtered_records if r.error_type is None]
        error_records = [r for r in filtered_records if r.error_type is not None]
        rate_limit_records = [r for r in filtered_records if r.rate_limited]
        
        # Calculate summary statistics
        total_requests = len(filtered_records)
        total_tokens = sum(r.total_tokens for r in successful_records)
        total_cost = sum(r.cost for r in successful_records)
        
        # Calculate average latency only for successful requests
        if successful_records:
            average_latency = sum(r.latency_ms for r in successful_records) / len(successful_records)
            latencies = [r.latency_ms for r in successful_records]
            p50_latency = statistics.median(latencies) if latencies else 0
            p95_latency = statistics.quantiles(latencies, n=20)[18] if len(latencies) > 1 else 0
            p99_latency = statistics.quantiles(latencies, n=100)[98] if len(latencies) > 1 else 0
        else:
            average_latency = 0
            p50_latency = p95_latency = p99_latency = 0
        
        # Provider breakdown
        provider_stats = defaultdict(lambda: {
            'requests': 0, 'tokens': 0, 'cost': 0.0, 'latency_ms': [], 'errors': 0
        })
        
        for record in successful_records:
            stats = provider_stats[record.provider]
            stats['requests'] += 1
            stats['tokens'] += record.total_tokens
            stats['cost'] += record.cost
            stats['latency_ms'].append(record.latency_ms)
        
        for record in error_records:
            stats = provider_stats[record.provider]
            stats['errors'] += 1
        
        # Calculate averages and efficiency for providers
        provider_breakdown = {}
        cost_efficiency = {}
        for provider_name, stats in provider_stats.items():
            avg_latency = sum(stats['latency_ms']) / len(stats['latency_ms']) if stats['latency_ms'] else 0
            cost_per_token = stats['cost'] / stats['tokens'] if stats['tokens'] > 0 else 0
            
            provider_breakdown[provider_name] = {
                'requests': stats['requests'],
                'tokens': stats['tokens'],
                'cost': stats['cost'],
                'average_latency_ms': avg_latency,
                'errors': stats['errors'],
                'error_rate': stats['errors'] / (stats['requests'] + stats['errors']) if (stats['requests'] + stats['errors']) > 0 else 0
            }
            
            if cost_per_token > 0:
                cost_efficiency[provider_name] = cost_per_token
        
        # Model breakdown
        model_stats = defaultdict(lambda: {
            'requests': 0, 'tokens': 0, 'cost': 0.0, 'latency_ms': [], 'errors': 0
        })
        
        for record in successful_records:
            stats = model_stats[record.model]
            stats['requests'] += 1
            stats['tokens'] += record.total_tokens
            stats['cost'] += record.cost
            stats['latency_ms'].append(record.latency_ms)
        
        for record in error_records:
            stats = model_stats[record.model]
            stats['errors'] += 1
        
        # Calculate averages for models
        model_breakdown = {}
        for model_name, stats in model_stats.items():
            avg_latency = sum(stats['latency_ms']) / len(stats['latency_ms']) if stats['latency_ms'] else 0
            cost_per_token = stats['cost'] / stats['tokens'] if stats['tokens'] > 0 else 0
            
            model_breakdown[model_name] = {
                'requests': stats['requests'],
                'tokens': stats['tokens'],
                'cost': stats['cost'],
                'average_latency_ms': avg_latency,
                'errors': stats['errors'],
                'error_rate': stats['errors'] / (stats['requests'] + stats['errors']) if (stats['requests'] + stats['errors']) > 0 else 0,
                'cost_per_token': cost_per_token
            }
        
        # Performance metrics
        performance_metrics = {
            'p50_latency_ms': p50_latency,
            'p95_latency_ms': p95_latency,
            'p99_latency_ms': p99_latency,
            'success_rate': len(successful_records) / total_requests if total_requests > 0 else 0,
            'throughput_rpm': total_requests / ((end_time - start_time).total_seconds() / 60) if (end_time - start_time).total_seconds() > 0 else 0
        }
        
        return UsageSummary(
            start_time=start_time,
            end_time=end_time,
            total_requests=total_requests,
            total_tokens=total_tokens,
            total_cost=total_cost,
            average_latency_ms=average_latency,
            provider_breakdown=provider_breakdown,
            model_breakdown=model_breakdown,
            error_count=len(error_records),
            rate_limit_count=len(rate_limit_records),
            cost_efficiency=cost_efficiency,
            performance_metrics=performance_metrics
        )
    
    def get_cost_by_experiment(self, experiment_id: str) -> Dict[str, float]:
        """Get cost breakdown by experiment.
        
        Args:
            experiment_id: MLflow experiment ID
            
        Returns:
            Dictionary mapping run IDs to costs
        """
        cost_by_run = defaultdict(float)
        
        with self._lock:
            for record in self._records:
                if record.experiment_id == experiment_id and record.run_id:
                    cost_by_run[record.run_id] += record.cost
        
        return dict(cost_by_run)
    
    def get_daily_usage(self, days: int = 30) -> List[Dict[str, Any]]:
        """Get daily usage for the last N days.
        
        Args:
            days: Number of days to include
            
        Returns:
            List of daily usage summaries
        """
        end_date = datetime.now().date()
        start_date = end_date - timedelta(days=days)
        
        daily_usage = []
        current_date = start_date
        
        while current_date <= end_date:
            day_start = datetime.combine(current_date, datetime.min.time())
            day_end = datetime.combine(current_date, datetime.max.time())
            
            summary = self.get_usage_summary(day_start, day_end)
            
            daily_usage.append({
                'date': current_date.isoformat(),
                'requests': summary.total_requests,
                'tokens': summary.total_tokens,
                'cost': summary.total_cost,
                'average_latency_ms': summary.average_latency_ms
            })
            
            current_date += timedelta(days=1)
        
        return daily_usage
    
    def get_cost_analysis(
        self,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None
    ) -> CostAnalysis:
        """Get detailed cost analysis.
        
        Args:
            start_time: Start of analysis period
            end_time: End of analysis period
            
        Returns:
            Detailed cost analysis
        """
        if end_time is None:
            end_time = datetime.now()
        if start_time is None:
            start_time = end_time - timedelta(days=30)
        
        # Filter successful records (exclude errors)
        filtered_records = []
        with self._lock:
            for record in self._records:
                if (start_time <= record.timestamp <= end_time and 
                    record.error_type is None and record.cost > 0):
                    filtered_records.append(record)
        
        if not filtered_records:
            return CostAnalysis(
                total_cost=0.0,
                cost_by_provider={},
                cost_by_model={},
                cost_by_experiment={},
                cost_trends=[],
                cost_efficiency_ranking=[],
                projected_monthly_cost=0.0,
                cost_savings_opportunities=[]
            )
        
        total_cost = sum(r.cost for r in filtered_records)
        
        # Cost by provider
        cost_by_provider = defaultdict(float)
        for record in filtered_records:
            cost_by_provider[record.provider] += record.cost
        
        # Cost by model
        cost_by_model = defaultdict(float)
        for record in filtered_records:
            cost_by_model[record.model] += record.cost
        
        # Cost by experiment
        cost_by_experiment = defaultdict(float)
        for record in filtered_records:
            if record.experiment_id:
                cost_by_experiment[record.experiment_id] += record.cost
        
        # Cost trends (daily)
        cost_trends = []
        current_date = start_time.date()
        end_date = end_time.date()
        
        while current_date <= end_date:
            day_start = datetime.combine(current_date, datetime.min.time())
            day_end = datetime.combine(current_date, datetime.max.time())
            
            day_cost = sum(
                r.cost for r in filtered_records 
                if day_start <= r.timestamp <= day_end
            )
            
            cost_trends.append({
                'date': current_date.isoformat(),
                'cost': day_cost,
                'requests': len([
                    r for r in filtered_records 
                    if day_start <= r.timestamp <= day_end
                ])
            })
            
            current_date += timedelta(days=1)
        
        # Cost efficiency ranking (cost per token)
        model_efficiency = {}
        for record in filtered_records:
            if record.model not in model_efficiency:
                model_efficiency[record.model] = {'cost': 0, 'tokens': 0}
            model_efficiency[record.model]['cost'] += record.cost
            model_efficiency[record.model]['tokens'] += record.total_tokens
        
        cost_efficiency_ranking = []
        for model, stats in model_efficiency.items():
            if stats['tokens'] > 0:
                cost_per_token = stats['cost'] / stats['tokens']
                cost_efficiency_ranking.append((model, cost_per_token))
        
        cost_efficiency_ranking.sort(key=lambda x: x[1])  # Sort by cost per token
        
        # Projected monthly cost
        days_in_period = (end_time - start_time).days
        if days_in_period > 0:
            daily_average = total_cost / days_in_period
            projected_monthly_cost = daily_average * 30
        else:
            projected_monthly_cost = 0.0
        
        # Cost savings opportunities
        cost_savings_opportunities = []
        
        # Find expensive models with cheaper alternatives
        if len(cost_efficiency_ranking) > 1:
            most_expensive = cost_efficiency_ranking[-1]
            least_expensive = cost_efficiency_ranking[0]
            
            if most_expensive[1] > least_expensive[1] * 2:  # More than 2x expensive
                potential_savings = (most_expensive[1] - least_expensive[1]) * model_efficiency[most_expensive[0]]['tokens']
                cost_savings_opportunities.append({
                    'type': 'model_substitution',
                    'description': f'Consider using {least_expensive[0]} instead of {most_expensive[0]}',
                    'potential_savings': potential_savings,
                    'current_model': most_expensive[0],
                    'suggested_model': least_expensive[0]
                })
        
        # Find high-cost experiments
        if cost_by_experiment:
            avg_experiment_cost = sum(cost_by_experiment.values()) / len(cost_by_experiment)
            for exp_id, cost in cost_by_experiment.items():
                if cost > avg_experiment_cost * 2:  # More than 2x average
                    cost_savings_opportunities.append({
                        'type': 'experiment_optimization',
                        'description': f'Experiment {exp_id} has unusually high costs',
                        'potential_savings': cost - avg_experiment_cost,
                        'experiment_id': exp_id,
                        'cost': cost
                    })
        
        return CostAnalysis(
            total_cost=total_cost,
            cost_by_provider=dict(cost_by_provider),
            cost_by_model=dict(cost_by_model),
            cost_by_experiment=dict(cost_by_experiment),
            cost_trends=cost_trends,
            cost_efficiency_ranking=cost_efficiency_ranking,
            projected_monthly_cost=projected_monthly_cost,
            cost_savings_opportunities=cost_savings_opportunities
        )
    
    def get_performance_analysis(
        self,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None
    ) -> PerformanceAnalysis:
        """Get detailed performance analysis.
        
        Args:
            start_time: Start of analysis period
            end_time: End of analysis period
            
        Returns:
            Detailed performance analysis
        """
        if end_time is None:
            end_time = datetime.now()
        if start_time is None:
            start_time = end_time - timedelta(days=7)
        
        # Filter records
        filtered_records = []
        with self._lock:
            for record in self._records:
                if start_time <= record.timestamp <= end_time:
                    filtered_records.append(record)
        
        if not filtered_records:
            return PerformanceAnalysis(
                average_latency_by_provider={},
                average_latency_by_model={},
                latency_percentiles={},
                throughput_analysis={},
                error_rates={},
                rate_limit_frequency={}
            )
        
        successful_records = [r for r in filtered_records if r.error_type is None]
        error_records = [r for r in filtered_records if r.error_type is not None]
        
        # Average latency by provider
        provider_latencies = defaultdict(list)
        for record in successful_records:
            provider_latencies[record.provider].append(record.latency_ms)
        
        average_latency_by_provider = {}
        for provider, latencies in provider_latencies.items():
            average_latency_by_provider[provider] = sum(latencies) / len(latencies)
        
        # Average latency by model
        model_latencies = defaultdict(list)
        for record in successful_records:
            model_latencies[record.model].append(record.latency_ms)
        
        average_latency_by_model = {}
        for model, latencies in model_latencies.items():
            average_latency_by_model[model] = sum(latencies) / len(latencies)
        
        # Latency percentiles
        latency_percentiles = {}
        for provider, latencies in provider_latencies.items():
            if len(latencies) > 1:
                latency_percentiles[provider] = {
                    'p50': statistics.median(latencies),
                    'p95': statistics.quantiles(latencies, n=20)[18] if len(latencies) > 1 else latencies[0],
                    'p99': statistics.quantiles(latencies, n=100)[98] if len(latencies) > 1 else latencies[0]
                }
            elif latencies:
                latency_percentiles[provider] = {
                    'p50': latencies[0],
                    'p95': latencies[0],
                    'p99': latencies[0]
                }
        
        # Throughput analysis (requests per minute)
        duration_minutes = (end_time - start_time).total_seconds() / 60
        throughput_analysis = {}
        
        provider_requests = defaultdict(int)
        for record in filtered_records:
            provider_requests[record.provider] += 1
        
        for provider, requests in provider_requests.items():
            throughput_analysis[provider] = requests / duration_minutes if duration_minutes > 0 else 0
        
        # Error rates
        error_rates = {}
        for provider in provider_requests.keys():
            total_requests = provider_requests[provider]
            error_count = len([r for r in error_records if r.provider == provider])
            error_rates[provider] = error_count / total_requests if total_requests > 0 else 0
        
        # Rate limit frequency
        rate_limit_frequency = defaultdict(int)
        for record in filtered_records:
            if record.rate_limited:
                rate_limit_frequency[record.provider] += 1
        
        return PerformanceAnalysis(
            average_latency_by_provider=average_latency_by_provider,
            average_latency_by_model=average_latency_by_model,
            latency_percentiles=latency_percentiles,
            throughput_analysis=throughput_analysis,
            error_rates=error_rates,
            rate_limit_frequency=dict(rate_limit_frequency)
        )
    
    def generate_usage_report(
        self,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
        include_recommendations: bool = True
    ) -> Dict[str, Any]:
        """Generate comprehensive usage report.
        
        Args:
            start_time: Start of report period
            end_time: End of report period
            include_recommendations: Whether to include optimization recommendations
            
        Returns:
            Comprehensive usage report
        """
        if end_time is None:
            end_time = datetime.now()
        if start_time is None:
            start_time = end_time - timedelta(days=30)
        
        # Get all analyses
        usage_summary = self.get_usage_summary(start_time, end_time)
        cost_analysis = self.get_cost_analysis(start_time, end_time)
        performance_analysis = self.get_performance_analysis(start_time, end_time)
        
        report = {
            'report_period': {
                'start_time': start_time.isoformat(),
                'end_time': end_time.isoformat(),
                'duration_days': (end_time - start_time).days
            },
            'summary': {
                'total_requests': usage_summary.total_requests,
                'total_tokens': usage_summary.total_tokens,
                'total_cost': usage_summary.total_cost,
                'average_latency_ms': usage_summary.average_latency_ms,
                'error_rate': usage_summary.error_count / usage_summary.total_requests if usage_summary.total_requests > 0 else 0,
                'success_rate': usage_summary.performance_metrics.get('success_rate', 0)
            },
            'cost_analysis': asdict(cost_analysis),
            'performance_analysis': asdict(performance_analysis),
            'provider_breakdown': usage_summary.provider_breakdown,
            'model_breakdown': usage_summary.model_breakdown
        }
        
        if include_recommendations:
            recommendations = []
            
            # Cost optimization recommendations
            for opportunity in cost_analysis.cost_savings_opportunities:
                recommendations.append({
                    'type': 'cost_optimization',
                    'priority': 'high' if opportunity['potential_savings'] > cost_analysis.total_cost * 0.1 else 'medium',
                    'description': opportunity['description'],
                    'potential_savings': opportunity['potential_savings']
                })
            
            # Performance recommendations
            if performance_analysis.error_rates:
                high_error_providers = [
                    provider for provider, rate in performance_analysis.error_rates.items()
                    if rate > 0.05  # More than 5% error rate
                ]
                
                for provider in high_error_providers:
                    recommendations.append({
                        'type': 'reliability',
                        'priority': 'high',
                        'description': f'Provider {provider} has high error rate ({performance_analysis.error_rates[provider]:.1%})',
                        'suggested_action': 'Review API configuration and implement better error handling'
                    })
            
            # Rate limiting recommendations
            if performance_analysis.rate_limit_frequency:
                for provider, count in performance_analysis.rate_limit_frequency.items():
                    if count > 0:
                        recommendations.append({
                            'type': 'rate_limiting',
                            'priority': 'medium',
                            'description': f'Provider {provider} hit rate limits {count} times',
                            'suggested_action': 'Implement request throttling or upgrade API plan'
                        })
            
            report['recommendations'] = recommendations
        
        return report
    
    def export_usage_data(
        self,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
        format: str = 'json'
    ) -> str:
        """Export usage data.
        
        Args:
            start_time: Start of time period
            end_time: End of time period
            format: Export format ('json' or 'csv')
            
        Returns:
            Exported data as string
        """
        if end_time is None:
            end_time = datetime.now()
        if start_time is None:
            start_time = end_time - timedelta(days=30)
        
        # Filter records
        filtered_records = []
        with self._lock:
            for record in self._records:
                if start_time <= record.timestamp <= end_time:
                    filtered_records.append(record)
        
        if format.lower() == 'csv':
            # Convert to CSV
            import csv
            import io
            
            output = io.StringIO()
            writer = csv.writer(output)
            
            # Header
            writer.writerow([
                'timestamp', 'provider', 'model', 'prompt_tokens',
                'completion_tokens', 'total_tokens', 'cost', 'latency_ms',
                'experiment_id', 'run_id', 'error_type', 'rate_limited'
            ])
            
            # Data
            for record in filtered_records:
                writer.writerow([
                    record.timestamp.isoformat(),
                    record.provider,
                    record.model,
                    record.prompt_tokens,
                    record.completion_tokens,
                    record.total_tokens,
                    record.cost,
                    record.latency_ms,
                    record.experiment_id or '',
                    record.run_id or '',
                    record.error_type or '',
                    record.rate_limited
                ])
            
            return output.getvalue()
        
        else:
            # Convert to JSON
            records_data = []
            for record in filtered_records:
                record_dict = asdict(record)
                record_dict['timestamp'] = record.timestamp.isoformat()
                records_data.append(record_dict)
            
            return json.dumps(records_data, indent=2)
    
    def clear_old_data(self, days_to_keep: int = 90) -> int:
        """Clear usage data older than specified days.
        
        Args:
            days_to_keep: Number of days of data to keep
            
        Returns:
            Number of records removed
        """
        cutoff_date = datetime.now() - timedelta(days=days_to_keep)
        
        with self._lock:
            original_count = len(self._records)
            self._records = [r for r in self._records if r.timestamp >= cutoff_date]
            removed_count = original_count - len(self._records)
        
        if removed_count > 0:
            self._save_data()
            logger.info(f"Removed {removed_count} old usage records")
        
        return removed_count
    
    def _load_data(self) -> None:
        """Load usage data from storage."""
        if not self.storage_path.exists():
            return
        
        try:
            with open(self.storage_path, 'r') as f:
                data = json.load(f)
            
            self._records = []
            for record_data in data:
                # Convert timestamp string back to datetime
                record_data['timestamp'] = datetime.fromisoformat(record_data['timestamp'])
                
                # Handle backward compatibility for new fields
                if 'error_type' not in record_data:
                    record_data['error_type'] = None
                if 'rate_limited' not in record_data:
                    record_data['rate_limited'] = False
                
                self._records.append(UsageRecord(**record_data))
            
            logger.info(f"Loaded {len(self._records)} usage records")
            
        except Exception as e:
            logger.error(f"Failed to load usage data: {e}")
            self._records = []
    
    def _save_data(self) -> None:
        """Save usage data to storage."""
        try:
            # Convert records to serializable format
            records_data = []
            with self._lock:
                for record in self._records:
                    record_dict = asdict(record)
                    record_dict['timestamp'] = record.timestamp.isoformat()
                    records_data.append(record_dict)
            
            # Write to file
            with open(self.storage_path, 'w') as f:
                json.dump(records_data, f, indent=2)
            
            logger.debug(f"Saved {len(records_data)} usage records")
            
        except Exception as e:
            logger.error(f"Failed to save usage data: {e}")
    
    def __del__(self):
        """Save data on destruction."""
        try:
            self._save_data()
        except:
            pass


# Global usage tracker instance
_usage_tracker: Optional[UsageTracker] = None


def get_usage_tracker(storage_path: Optional[str] = None) -> UsageTracker:
    """Get global usage tracker instance.
    
    Args:
        storage_path: Optional storage path (only used on first call)
        
    Returns:
        UsageTracker instance
    """
    global _usage_tracker
    
    if _usage_tracker is None:
        _usage_tracker = UsageTracker(storage_path)
    
    return _usage_tracker