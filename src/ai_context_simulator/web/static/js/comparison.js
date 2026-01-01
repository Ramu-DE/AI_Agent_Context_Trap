/**
 * Comparison View JavaScript for AI Context Failure Simulator
 */

class ComparisonApp {
    constructor() {
        this.scenarios = [];
        this.models = [];
        this.currentScenario = null;
        this.selectedModels = [];
        this.comparisonChart = null;
        this.comparisonResults = null;
        
        this.init();
    }
    
    init() {
        this.setupEventListeners();
        this.loadScenarios();
        this.loadModels();
        this.initializeChart();
    }
    
    setupEventListeners() {
        // Scenario selection
        document.getElementById('comparisonScenario').addEventListener('change', (e) => {
            this.selectScenario(e.target.value);
        });
        
        // Model selection (multiple)
        document.getElementById('comparisonModels').addEventListener('change', (e) => {
            this.updateSelectedModels();
        });
        
        // Context quality controls
        document.getElementById('contextNoiseRatio').addEventListener('input', (e) => {
            document.getElementById('contextNoiseValue').textContent = e.target.value;
            this.updateContextQuality();
        });
        
        document.getElementById('conflictLevel').addEventListener('input', (e) => {
            const levels = ['Low', 'Medium', 'High'];
            document.getElementById('conflictLevelValue').textContent = levels[parseInt(e.target.value)];
            this.updateContextQuality();
        });
        
        document.getElementById('patternComplexity').addEventListener('input', (e) => {
            const levels = ['Simple', 'Medium', 'Complex'];
            document.getElementById('patternComplexityValue').textContent = levels[parseInt(e.target.value)];
            this.updateContextQuality();
        });
        
        // Action buttons
        document.getElementById('runComparisonBtn').addEventListener('click', () => {
            this.runComparison();
        });
        
        document.getElementById('resetContextBtn').addEventListener('click', () => {
            this.resetContextControls();
        });
    }
    
    async loadScenarios() {
        try {
            const response = await fetch('/api/scenarios');
            const data = await response.json();
            
            if (data.success) {
                this.scenarios = data.scenarios;
                this.populateScenarioSelect();
            } else {
                this.showError('Failed to load scenarios: ' + data.error);
            }
        } catch (error) {
            this.showError('Error loading scenarios: ' + error.message);
        }
    }
    
    async loadModels() {
        try {
            const response = await fetch('/api/models');
            const data = await response.json();
            
            if (data.success) {
                this.models = data.models;
                this.populateModelSelect();
            } else {
                this.showError('Failed to load models: ' + data.error);
            }
        } catch (error) {
            this.showError('Error loading models: ' + error.message);
        }
    }
    
    populateScenarioSelect() {
        const select = document.getElementById('comparisonScenario');
        select.innerHTML = '<option value="">Select scenario...</option>';
        
        this.scenarios.forEach(scenario => {
            const option = document.createElement('option');
            option.value = scenario.id;
            option.textContent = `${scenario.name} (${scenario.type})`;
            select.appendChild(option);
        });
    }
    
    populateModelSelect() {
        const select = document.getElementById('comparisonModels');
        select.innerHTML = '';
        
        this.models.forEach(model => {
            const option = document.createElement('option');
            option.value = JSON.stringify({
                provider: model.provider,
                model_name: model.model_name
            });
            option.textContent = model.display_name;
            select.appendChild(option);
        });
    }
    
    selectScenario(scenarioId) {
        if (!scenarioId) {
            this.currentScenario = null;
            return;
        }
        
        this.currentScenario = this.scenarios.find(s => s.id === scenarioId);
        if (this.currentScenario) {
            // Update context controls based on scenario
            this.updateContextControlsFromScenario();
        }
    }
    
    updateSelectedModels() {
        const select = document.getElementById('comparisonModels');
        this.selectedModels = Array.from(select.selectedOptions).map(option => {
            return JSON.parse(option.value);
        });
    }
    
    updateContextControlsFromScenario() {
        if (!this.currentScenario) return;
        
        const noiseRatio = this.currentScenario.noise_config.ratio;
        document.getElementById('contextNoiseRatio').value = noiseRatio;
        document.getElementById('contextNoiseValue').textContent = noiseRatio;
    }
    
    updateContextQuality() {
        // This would trigger real-time updates if enabled
        // For now, just visual feedback
        console.log('Context quality updated');
    }
    
    resetContextControls() {
        document.getElementById('contextNoiseRatio').value = 0.5;
        document.getElementById('contextNoiseValue').textContent = '0.5';
        document.getElementById('conflictLevel').value = 1;
        document.getElementById('conflictLevelValue').textContent = 'Medium';
        document.getElementById('patternComplexity').value = 1;
        document.getElementById('patternComplexityValue').textContent = 'Medium';
    }
    
    async runComparison() {
        if (!this.currentScenario) {
            this.showError('Please select a scenario first');
            return;
        }
        
        if (this.selectedModels.length < 2) {
            this.showError('Please select at least 2 models for comparison');
            return;
        }
        
        this.showLoading(true);
        
        try {
            // Prepare model configurations
            const modelConfigs = this.selectedModels.map(model => ({
                ...model,
                temperature: 0.7,
                max_tokens: 1000
            }));
            
            const response = await fetch('/api/compare', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({
                    scenario_id: this.currentScenario.id,
                    model_configs: modelConfigs,
                    iterations: 1
                })
            });
            
            const data = await response.json();
            
            if (data.success) {
                this.comparisonResults = data.result;
                this.displayComparisonResults(data.result);
                this.updateComparisonChart(data.result);
                this.performContextVsModelAnalysis(data.result);
                this.showComparisonSections();
            } else {
                this.showError('Comparison failed: ' + data.error);
            }
        } catch (error) {
            this.showError('Error running comparison: ' + error.message);
        } finally {
            this.showLoading(false);
        }
    }
    
    displayComparisonResults(comparison) {
        const container = document.getElementById('comparisonResults');
        container.innerHTML = '';
        
        // Sort results by performance
        const sortedResults = [...comparison.results].sort((a, b) => 
            b.performance.task_success_rate - a.performance.task_success_rate
        );
        
        sortedResults.forEach((result, index) => {
            const card = this.createModelComparisonCard(result, index);
            container.appendChild(card);
        });
        
        // Add comparison insights
        this.updateComparisonInsights(comparison);
    }
    
    createModelComparisonCard(result, rank) {
        const model = result.model_config_used;
        const performance = result.performance;
        
        const card = document.createElement('div');
        card.className = `col-md-6 col-lg-4 mb-4`;
        
        const rankClass = rank === 0 ? 'winner' : rank === 1 ? 'runner-up' : '';
        const badgeClass = rank === 0 ? 'bg-success' : rank === 1 ? 'bg-warning' : 'bg-secondary';
        const badgeText = rank === 0 ? '🏆 Winner' : rank === 1 ? '🥈 Runner-up' : `#${rank + 1}`;
        
        card.innerHTML = `
            <div class="card comparison-card ${rankClass}">
                <div class="model-header ${rankClass}">
                    <h5 class="model-title">${model.provider}</h5>
                    <p class="model-subtitle">${model.model_name}</p>
                    <span class="badge ${badgeClass} performance-badge">${badgeText}</span>
                </div>
                <div class="card-body">
                    <div class="metrics-grid">
                        <div class="metric-item ${this.getBestMetricClass('task_success_rate', performance.task_success_rate, result)}">
                            <span class="metric-value-large">${(performance.task_success_rate * 100).toFixed(1)}%</span>
                            <div class="metric-label-small">Success Rate</div>
                        </div>
                        <div class="metric-item ${this.getBestMetricClass('response_quality', performance.response_quality, result)}">
                            <span class="metric-value-large">${performance.response_quality.toFixed(1)}</span>
                            <div class="metric-label-small">Quality /10</div>
                        </div>
                        <div class="metric-item ${this.getBestMetricClass('latency_ms', performance.latency_ms, result, true)}">
                            <span class="metric-value-large">${performance.latency_ms}</span>
                            <div class="metric-label-small">Latency (ms)</div>
                        </div>
                        <div class="metric-item ${this.getBestMetricClass('cost_per_task', performance.cost_per_task, result, true)}">
                            <span class="metric-value-large">$${performance.cost_per_task.toFixed(4)}</span>
                            <div class="metric-label-small">Cost/Task</div>
                        </div>
                    </div>
                    
                    <div class="mt-3">
                        <h6>Agent Response</h6>
                        <div class="response-display">
                            ${result.agent_responses && result.agent_responses.length > 0 
                                ? result.agent_responses[0].content 
                                : 'No response available'}
                        </div>
                    </div>
                    
                    <div class="mt-3">
                        <h6>Context Stats</h6>
                        <div class="row">
                            <div class="col-6">
                                <small class="text-muted">Signal Ratio</small>
                                <div class="fw-bold">${(result.context_stats.signal_ratio * 100).toFixed(1)}%</div>
                            </div>
                            <div class="col-6">
                                <small class="text-muted">Total Tokens</small>
                                <div class="fw-bold">${result.context_stats.total_tokens}</div>
                            </div>
                        </div>
                    </div>
                </div>
            </div>
        `;
        
        return card;
    }
    
    getBestMetricClass(metricName, value, result, lowerIsBetter = false) {
        if (!this.comparisonResults) return '';
        
        const allValues = this.comparisonResults.results.map(r => r.performance[metricName]);
        const bestValue = lowerIsBetter ? Math.min(...allValues) : Math.max(...allValues);
        const worstValue = lowerIsBetter ? Math.max(...allValues) : Math.min(...allValues);
        
        if (value === bestValue) return 'best';
        if (value === worstValue && allValues.length > 2) return 'worst';
        return '';
    }
    
    updateComparisonInsights(comparison) {
        const insights = [];
        const results = comparison.results;
        
        // Find best and worst performers
        const bestResult = results.reduce((best, current) => 
            current.performance.task_success_rate > best.performance.task_success_rate ? current : best
        );
        
        const worstResult = results.reduce((worst, current) => 
            current.performance.task_success_rate < worst.performance.task_success_rate ? current : worst
        );
        
        const performanceGap = bestResult.performance.task_success_rate - worstResult.performance.task_success_rate;
        
        if (performanceGap > 0.2) {
            insights.push({
                icon: '⚠️',
                text: `Significant performance gap (${(performanceGap * 100).toFixed(1)}%) between best and worst models`,
                type: 'negative'
            });
        } else if (performanceGap < 0.05) {
            insights.push({
                icon: '✅',
                text: 'Models show similar performance - context quality may be the limiting factor',
                type: 'positive'
            });
        }
        
        // Cost analysis
        const costs = results.map(r => r.performance.cost_per_task);
        const maxCost = Math.max(...costs);
        const minCost = Math.min(...costs);
        
        if (maxCost > minCost * 2) {
            insights.push({
                icon: '💰',
                text: `Cost varies significantly - cheapest model costs ${((minCost/maxCost) * 100).toFixed(0)}% of most expensive`,
                type: 'neutral'
            });
        }
        
        // Latency analysis
        const latencies = results.map(r => r.performance.latency_ms);
        const avgLatency = latencies.reduce((a, b) => a + b, 0) / latencies.length;
        
        if (avgLatency > 2000) {
            insights.push({
                icon: '🐌',
                text: 'High average latency detected - consider optimizing context size',
                type: 'negative'
            });
        } else if (avgLatency < 1000) {
            insights.push({
                icon: '⚡',
                text: 'Good response times across all models',
                type: 'positive'
            });
        }
        
        this.displayInsights(insights);
    }
    
    displayInsights(insights) {
        const container = document.getElementById('comparisonInsights');
        
        if (insights.length === 0) {
            container.innerHTML = '<p class="text-muted">No specific insights available.</p>';
            return;
        }
        
        const html = insights.map(insight => `
            <div class="insight-item insight-${insight.type}">
                <span class="insight-icon">${insight.icon}</span>
                ${insight.text}
            </div>
        `).join('');
        
        container.innerHTML = html;
    }
    
    initializeChart() {
        const ctx = document.getElementById('comparisonChart').getContext('2d');
        this.comparisonChart = new Chart(ctx, {
            type: 'radar',
            data: {
                labels: ['Success Rate', 'Quality', 'Speed', 'Cost Efficiency', 'Instruction Following'],
                datasets: []
            },
            options: {
                responsive: true,
                scales: {
                    r: {
                        beginAtZero: true,
                        max: 1
                    }
                },
                plugins: {
                    legend: {
                        position: 'bottom'
                    }
                }
            }
        });
    }
    
    updateComparisonChart(comparison) {
        const chart = this.comparisonChart;
        const colors = [
            'rgba(255, 99, 132, 0.6)',
            'rgba(54, 162, 235, 0.6)',
            'rgba(255, 205, 86, 0.6)',
            'rgba(75, 192, 192, 0.6)',
            'rgba(153, 102, 255, 0.6)'
        ];
        
        chart.data.datasets = comparison.results.map((result, index) => {
            const performance = result.performance;
            const model = result.model_config_used;
            
            return {
                label: `${model.provider}:${model.model_name}`,
                data: [
                    performance.task_success_rate,
                    performance.response_quality / 10, // Normalize to 0-1
                    Math.max(0, 1 - (performance.latency_ms / 5000)), // Normalize speed (lower latency = higher score)
                    Math.max(0, 1 - (performance.cost_per_task / 0.05)), // Normalize cost efficiency
                    performance.instruction_following_rate
                ],
                backgroundColor: colors[index % colors.length],
                borderColor: colors[index % colors.length].replace('0.6', '1'),
                borderWidth: 2
            };
        });
        
        chart.update();
    }
    
    performContextVsModelAnalysis(comparison) {
        // Simulate context vs model analysis
        // In a real implementation, this would involve running the same scenario
        // with different context qualities and model capabilities
        
        const results = comparison.results;
        const avgPerformance = results.reduce((sum, r) => sum + r.performance.task_success_rate, 0) / results.length;
        
        // Simulate clean vs polluted context impact
        const cleanContextPerformance = Math.min(1.0, avgPerformance * 1.3);
        const pollutedContextPerformance = Math.max(0.1, avgPerformance * 0.7);
        
        // Simulate basic vs advanced model impact
        const basicModelPerformance = Math.max(0.1, avgPerformance * 0.9);
        const advancedModelPerformance = Math.min(1.0, avgPerformance * 1.1);
        
        // Update progress bars
        this.updateProgressBar('cleanContextBar', 'cleanContextValue', cleanContextPerformance);
        this.updateProgressBar('pollutedContextBar', 'pollutedContextValue', pollutedContextPerformance);
        this.updateProgressBar('basicModelBar', 'basicModelValue', basicModelPerformance);
        this.updateProgressBar('advancedModelBar', 'advancedModelValue', advancedModelPerformance);
        
        // Generate conclusion
        const contextImprovement = cleanContextPerformance - pollutedContextPerformance;
        const modelImprovement = advancedModelPerformance - basicModelPerformance;
        
        let conclusion;
        if (contextImprovement > modelImprovement * 1.5) {
            conclusion = '🎯 Context quality improvements provide significantly better ROI than model upgrades for this scenario.';
        } else if (modelImprovement > contextImprovement * 1.5) {
            conclusion = '🚀 Model upgrades provide better performance gains than context improvements for this scenario.';
        } else {
            conclusion = '⚖️ Both context improvements and model upgrades provide similar benefits - consider a combined approach.';
        }
        
        document.getElementById('analysisConclusion').innerHTML = conclusion;
        document.getElementById('analysisConclusion').className = 'alert alert-success';
    }
    
    updateProgressBar(barId, valueId, performance) {
        const percentage = performance * 100;
        document.getElementById(barId).style.width = `${percentage}%`;
        document.getElementById(valueId).textContent = `${percentage.toFixed(1)}%`;
    }
    
    showComparisonSections() {
        document.getElementById('comparisonResults').style.display = 'block';
        document.getElementById('metricsComparison').style.display = 'block';
        document.getElementById('contextVsModelAnalysis').style.display = 'block';
        
        // Scroll to results
        document.getElementById('comparisonResults').scrollIntoView({ 
            behavior: 'smooth', 
            block: 'start' 
        });
    }
    
    showLoading(show) {
        document.getElementById('loadingOverlay').style.display = show ? 'flex' : 'none';
    }
    
    showError(message) {
        alert('Error: ' + message);
        console.error(message);
    }
}

// Initialize the comparison app when the page loads
document.addEventListener('DOMContentLoaded', () => {
    new ComparisonApp();
});