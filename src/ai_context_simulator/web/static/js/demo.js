/**
 * AI Context Failure Simulator Demo JavaScript
 */

class DemoApp {
    constructor() {
        this.scenarios = [];
        this.models = [];
        this.currentScenario = null;
        this.currentModel = null;
        this.performanceChart = null;
        this.realTimeEnabled = false;
        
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
        document.getElementById('scenarioSelect').addEventListener('change', (e) => {
            this.selectScenario(e.target.value);
        });
        
        // Model selection
        document.getElementById('modelSelect').addEventListener('change', (e) => {
            this.selectModel(e.target.value);
        });
        
        // Parameter controls
        document.getElementById('noiseRatio').addEventListener('input', (e) => {
            document.getElementById('noiseRatioValue').textContent = e.target.value;
            if (this.realTimeEnabled) {
                this.updateParametersRealTime();
            }
        });
        
        // Real-time updates toggle
        document.getElementById('realTimeUpdates').addEventListener('change', (e) => {
            this.realTimeEnabled = e.target.checked;
        });
        
        // Action buttons
        document.getElementById('runSimulationBtn').addEventListener('click', () => {
            this.runSimulation();
        });
        
        document.getElementById('previewContextBtn').addEventListener('click', () => {
            this.previewContext();
        });
        
        document.getElementById('compareModelsBtn').addEventListener('click', () => {
            this.compareModels();
        });
        
        document.getElementById('createScenarioBtn').addEventListener('click', () => {
            this.showCreateScenarioModal();
        });
        
        // Modal buttons
        document.getElementById('saveScenarioBtn').addEventListener('click', () => {
            this.saveScenario();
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
        const select = document.getElementById('scenarioSelect');
        select.innerHTML = '<option value="">Select a scenario...</option>';
        
        this.scenarios.forEach(scenario => {
            const option = document.createElement('option');
            option.value = scenario.id;
            option.textContent = `${scenario.name} (${scenario.type})`;
            select.appendChild(option);
        });
    }
    
    populateModelSelect() {
        const select = document.getElementById('modelSelect');
        select.innerHTML = '<option value="">Select a model...</option>';
        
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
            // Update noise ratio slider to match scenario
            const noiseRatio = this.currentScenario.noise_config.ratio;
            document.getElementById('noiseRatio').value = noiseRatio;
            document.getElementById('noiseRatioValue').textContent = noiseRatio;
        }
    }
    
    selectModel(modelJson) {
        if (!modelJson) {
            this.currentModel = null;
            return;
        }
        
        try {
            this.currentModel = JSON.parse(modelJson);
        } catch (error) {
            this.showError('Invalid model selection');
        }
    }
    
    async previewContext() {
        if (!this.currentScenario) {
            this.showError('Please select a scenario first');
            return;
        }
        
        this.showLoading(true);
        
        try {
            // Update scenario with current parameters
            const updatedScenario = { ...this.currentScenario };
            updatedScenario.noise_config.ratio = parseFloat(document.getElementById('noiseRatio').value);
            
            const response = await fetch('/api/context/preview', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({
                    scenario: updatedScenario
                })
            });
            
            const data = await response.json();
            
            if (data.success) {
                this.displayContext(data.context_content, data.context_stats);
            } else {
                this.showError('Failed to preview context: ' + data.error);
            }
        } catch (error) {
            this.showError('Error previewing context: ' + error.message);
        } finally {
            this.showLoading(false);
        }
    }
    
    async runSimulation() {
        if (!this.currentScenario || !this.currentModel) {
            this.showError('Please select both a scenario and model');
            return;
        }
        
        this.showLoading(true);
        
        try {
            const iterations = parseInt(document.getElementById('iterations').value);
            
            const response = await fetch('/api/simulate', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({
                    scenario_id: this.currentScenario.id,
                    model_config: {
                        ...this.currentModel,
                        temperature: 0.7,
                        max_tokens: 1000
                    },
                    iterations: iterations
                })
            });
            
            const data = await response.json();
            
            if (data.success) {
                this.displaySimulationResults(data.result);
                this.updateQuickStats(data.result.performance);
                this.updateChart(data.result);
            } else {
                this.showError('Simulation failed: ' + data.error);
            }
        } catch (error) {
            this.showError('Error running simulation: ' + error.message);
        } finally {
            this.showLoading(false);
        }
    }
    
    async compareModels() {
        if (!this.currentScenario) {
            this.showError('Please select a scenario first');
            return;
        }
        
        if (this.models.length < 2) {
            this.showError('Need at least 2 models for comparison');
            return;
        }
        
        this.showLoading(true);
        
        try {
            // Use first 3 models for comparison
            const modelConfigs = this.models.slice(0, 3).map(model => ({
                provider: model.provider,
                model_name: model.model_name,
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
                this.displayComparisonResults(data.result);
                document.getElementById('comparisonCard').style.display = 'block';
            } else {
                this.showError('Comparison failed: ' + data.error);
            }
        } catch (error) {
            this.showError('Error comparing models: ' + error.message);
        } finally {
            this.showLoading(false);
        }
    }
    
    async updateParametersRealTime() {
        if (!this.currentScenario || !this.currentModel) {
            return;
        }
        
        try {
            const noiseRatio = parseFloat(document.getElementById('noiseRatio').value);
            
            const response = await fetch('/api/parameters/adjust', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({
                    scenario_id: this.currentScenario.id,
                    updates: {
                        noise_config: {
                            ...this.currentScenario.noise_config,
                            ratio: noiseRatio
                        }
                    },
                    run_simulation: true,
                    model_config: {
                        ...this.currentModel,
                        temperature: 0.7,
                        max_tokens: 1000
                    }
                })
            });
            
            const data = await response.json();
            
            if (data.success) {
                this.currentScenario = data.scenario;
                if (data.simulation_result) {
                    this.displaySimulationResults(data.simulation_result);
                    this.updateQuickStats(data.simulation_result.performance);
                }
            }
        } catch (error) {
            console.error('Real-time update error:', error);
        }
    }
    
    displayContext(contextContent, contextStats) {
        const display = document.getElementById('contextDisplay');
        
        // Parse and highlight context content
        const highlightedContent = this.highlightContext(contextContent, contextStats);
        display.innerHTML = highlightedContent;
        
        // Update badges
        document.getElementById('signalBadge').textContent = `Signal: ${contextStats.signal_tokens}`;
        document.getElementById('noiseBadge').textContent = `Noise: ${contextStats.noise_tokens}`;
        document.getElementById('totalBadge').textContent = `Total: ${contextStats.total_tokens}`;
        
        // Add fade-in animation
        display.classList.add('fade-in');
    }
    
    highlightContext(content, stats) {
        // Simple highlighting based on content patterns
        let highlighted = content;
        
        // Highlight critical instructions (assuming they're in the content)
        if (this.currentScenario && this.currentScenario.critical_instructions) {
            this.currentScenario.critical_instructions.forEach(instruction => {
                const regex = new RegExp(this.escapeRegex(instruction), 'gi');
                highlighted = highlighted.replace(regex, `<span class="signal">${instruction}</span>`);
            });
        }
        
        // Highlight noise patterns (simplified)
        const noisePatterns = [
            /\[LOG\].*$/gm,
            /DEBUG:.*$/gm,
            /INFO:.*$/gm,
            /Previous conversation:.*$/gm
        ];
        
        noisePatterns.forEach(pattern => {
            highlighted = highlighted.replace(pattern, match => 
                `<span class="noise">${match}</span>`
            );
        });
        
        // Highlight conflicts
        const conflictPatterns = [
            /do not.*$/gmi,
            /never.*$/gmi,
            /avoid.*$/gmi,
            /old policy.*$/gmi
        ];
        
        conflictPatterns.forEach(pattern => {
            highlighted = highlighted.replace(pattern, match => 
                `<span class="conflict">${match}</span>`
            );
        });
        
        return highlighted;
    }
    
    displaySimulationResults(result) {
        const container = document.getElementById('simulationResults');
        const performance = result.performance;
        
        const html = `
            <div class="result-metric">
                <span class="metric-label">Success Rate</span>
                <span class="metric-value ${this.getMetricClass(performance.task_success_rate)}">
                    ${(performance.task_success_rate * 100).toFixed(1)}%
                </span>
            </div>
            <div class="result-metric">
                <span class="metric-label">Instruction Following</span>
                <span class="metric-value ${this.getMetricClass(performance.instruction_following_rate)}">
                    ${(performance.instruction_following_rate * 100).toFixed(1)}%
                </span>
            </div>
            <div class="result-metric">
                <span class="metric-label">Response Quality</span>
                <span class="metric-value">
                    ${performance.response_quality.toFixed(1)}/10
                </span>
            </div>
            <div class="result-metric">
                <span class="metric-label">Latency</span>
                <span class="metric-value">
                    ${performance.latency_ms}ms
                </span>
            </div>
            <div class="result-metric">
                <span class="metric-label">Cost per Task</span>
                <span class="metric-value">
                    $${performance.cost_per_task.toFixed(4)}
                </span>
            </div>
        `;
        
        container.innerHTML = html;
        container.classList.add('slide-in');
        
        // Display agent response
        if (result.agent_responses && result.agent_responses.length > 0) {
            this.displayAgentResponse(result.agent_responses[0]);
        }
        
        // Update insights
        this.updateInsights(result);
    }
    
    displayAgentResponse(response) {
        const container = document.getElementById('agentResponse');
        
        const html = `
            <div class="agent-response">
                <div>${response.content}</div>
                <div class="response-meta">
                    <strong>Model:</strong> ${response.model_config_used.provider}:${response.model_config_used.model_name} | 
                    <strong>Tokens:</strong> ${response.token_count || 'N/A'} | 
                    <strong>Latency:</strong> ${response.latency_ms}ms
                </div>
            </div>
        `;
        
        container.innerHTML = html;
    }
    
    displayComparisonResults(comparison) {
        const container = document.getElementById('comparisonResults');
        
        let html = '<table class="comparison-table table table-striped">';
        html += '<thead><tr><th>Model</th><th>Success Rate</th><th>Quality</th><th>Latency</th><th>Cost</th></tr></thead>';
        html += '<tbody>';
        
        // Find best scores for highlighting
        const bestSuccess = Math.max(...comparison.results.map(r => r.performance.task_success_rate));
        const bestQuality = Math.max(...comparison.results.map(r => r.performance.response_quality));
        const bestLatency = Math.min(...comparison.results.map(r => r.performance.latency_ms));
        const bestCost = Math.min(...comparison.results.map(r => r.performance.cost_per_task));
        
        comparison.results.forEach(result => {
            const perf = result.performance;
            const model = result.model_config_used;
            
            html += '<tr>';
            html += `<td>${model.provider}:${model.model_name}</td>`;
            html += `<td class="${perf.task_success_rate === bestSuccess ? 'best-score' : ''}">
                        ${(perf.task_success_rate * 100).toFixed(1)}%
                     </td>`;
            html += `<td class="${perf.response_quality === bestQuality ? 'best-score' : ''}">
                        ${perf.response_quality.toFixed(1)}/10
                     </td>`;
            html += `<td class="${perf.latency_ms === bestLatency ? 'best-score' : ''}">
                        ${perf.latency_ms}ms
                     </td>`;
            html += `<td class="${perf.cost_per_task === bestCost ? 'best-score' : ''}">
                        $${perf.cost_per_task.toFixed(4)}
                     </td>`;
            html += '</tr>';
        });
        
        html += '</tbody></table>';
        
        container.innerHTML = html;
    }
    
    updateQuickStats(performance) {
        document.getElementById('successRate').textContent = 
            (performance.task_success_rate * 100).toFixed(1) + '%';
        document.getElementById('avgLatency').textContent = 
            performance.latency_ms + 'ms';
    }
    
    updateInsights(result) {
        const insights = [];
        const perf = result.performance;
        
        if (perf.task_success_rate < 0.5) {
            insights.push('Low success rate suggests context quality issues');
        }
        
        if (perf.instruction_following_rate < 0.7) {
            insights.push('Instructions may be buried in noise - consider reducing noise ratio');
        }
        
        if (result.context_stats.signal_ratio < 0.3) {
            insights.push('Signal-to-noise ratio is very low - context cleanup recommended');
        }
        
        if (perf.cost_per_task > 0.02) {
            insights.push('High cost per task - context optimization could reduce expenses');
        }
        
        if (insights.length === 0) {
            insights.push('Performance looks good - context quality appears optimal');
        }
        
        const list = document.getElementById('insightsList');
        list.innerHTML = insights.map(insight => `<li>${insight}</li>`).join('');
    }
    
    initializeChart() {
        const ctx = document.getElementById('performanceChart').getContext('2d');
        this.performanceChart = new Chart(ctx, {
            type: 'line',
            data: {
                labels: [],
                datasets: [{
                    label: 'Success Rate',
                    data: [],
                    borderColor: 'rgb(75, 192, 192)',
                    backgroundColor: 'rgba(75, 192, 192, 0.2)',
                    tension: 0.1
                }, {
                    label: 'Cost per Task',
                    data: [],
                    borderColor: 'rgb(255, 99, 132)',
                    backgroundColor: 'rgba(255, 99, 132, 0.2)',
                    tension: 0.1,
                    yAxisID: 'y1'
                }]
            },
            options: {
                responsive: true,
                scales: {
                    y: {
                        type: 'linear',
                        display: true,
                        position: 'left',
                        max: 1,
                        min: 0
                    },
                    y1: {
                        type: 'linear',
                        display: true,
                        position: 'right',
                        grid: {
                            drawOnChartArea: false,
                        },
                    }
                }
            }
        });
    }
    
    updateChart(result) {
        const chart = this.performanceChart;
        const timestamp = new Date().toLocaleTimeString();
        
        chart.data.labels.push(timestamp);
        chart.data.datasets[0].data.push(result.performance.task_success_rate);
        chart.data.datasets[1].data.push(result.performance.cost_per_task);
        
        // Keep only last 10 data points
        if (chart.data.labels.length > 10) {
            chart.data.labels.shift();
            chart.data.datasets[0].data.shift();
            chart.data.datasets[1].data.shift();
        }
        
        chart.update();
    }
    
    showCreateScenarioModal() {
        const modal = new bootstrap.Modal(document.getElementById('scenarioModal'));
        modal.show();
    }
    
    async saveScenario() {
        const form = document.getElementById('scenarioForm');
        const formData = new FormData(form);
        
        const scenarioData = {
            name: document.getElementById('scenarioName').value,
            description: document.getElementById('scenarioDescription').value,
            type: document.getElementById('scenarioType').value,
            base_context: document.getElementById('baseContext').value,
            critical_instructions: document.getElementById('criticalInstructions').value.split('\n').filter(line => line.trim()),
            domain: document.getElementById('domain').value,
            noise_config: {
                ratio: 0.5,
                types: ['logs', 'documentation'],
                realism: 'medium'
            },
            success_criteria: {
                target_accuracy: 0.8,
                required_instruction_following: true
            }
        };
        
        try {
            const response = await fetch('/api/scenarios', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify(scenarioData)
            });
            
            const data = await response.json();
            
            if (data.success) {
                // Close modal
                const modal = bootstrap.Modal.getInstance(document.getElementById('scenarioModal'));
                modal.hide();
                
                // Reload scenarios
                await this.loadScenarios();
                
                // Clear form
                form.reset();
                
                this.showSuccess('Scenario created successfully');
            } else {
                this.showError('Failed to create scenario: ' + data.error);
            }
        } catch (error) {
            this.showError('Error creating scenario: ' + error.message);
        }
    }
    
    getMetricClass(value) {
        if (value >= 0.8) return 'success';
        if (value >= 0.6) return 'warning';
        return 'danger';
    }
    
    escapeRegex(string) {
        return string.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
    }
    
    showLoading(show) {
        document.getElementById('loadingOverlay').style.display = show ? 'flex' : 'none';
    }
    
    showError(message) {
        // Simple error display - in production you'd want a proper toast/notification system
        alert('Error: ' + message);
        console.error(message);
    }
    
    showSuccess(message) {
        // Simple success display - in production you'd want a proper toast/notification system
        console.log('Success: ' + message);
    }
}

// Initialize the demo app when the page loads
document.addEventListener('DOMContentLoaded', () => {
    new DemoApp();
});