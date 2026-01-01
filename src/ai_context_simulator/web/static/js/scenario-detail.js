/**
 * Scenario Detail View JavaScript
 */

class ScenarioDetailApp {
    constructor() {
        this.currentScenario = null;
        this.contextContent = null;
        this.contextStats = null;
        this.highlightingEnabled = true;
        this.editingInstructionIndex = -1;
        
        this.init();
    }
    
    init() {
        this.setupEventListeners();
        this.loadScenarioFromUrl();
    }
    
    setupEventListeners() {
        // Configuration controls
        document.getElementById('configNoiseRatio').addEventListener('input', (e) => {
            document.getElementById('configNoiseValue').textContent = e.target.value;
            this.updateConfiguration();
        });
        
        document.getElementById('targetAccuracy').addEventListener('input', (e) => {
            document.getElementById('targetAccuracyValue').textContent = e.target.value;
        });
        
        // Context controls
        document.getElementById('toggleHighlightBtn').addEventListener('click', () => {
            this.toggleHighlighting();
        });
        
        document.getElementById('analyzeContextBtn').addEventListener('click', () => {
            this.analyzeContext();
        });
        
        // Action buttons
        document.getElementById('previewContextBtn').addEventListener('click', () => {
            this.previewContext();
        });
        
        document.getElementById('testScenarioBtn').addEventListener('click', () => {
            this.testScenario();
        });
        
        document.getElementById('runAnalysisBtn').addEventListener('click', () => {
            this.runFullAnalysis();
        });
        
        document.getElementById('updateConfigBtn').addEventListener('click', () => {
            this.saveConfiguration();
        });
        
        document.getElementById('addInstructionBtn').addEventListener('click', () => {
            this.addInstruction();
        });
        
        // Modal buttons
        document.getElementById('saveInstructionBtn').addEventListener('click', () => {
            this.saveInstruction();
        });
        
        // Export and duplicate
        document.getElementById('exportScenarioBtn').addEventListener('click', () => {
            this.exportScenario();
        });
        
        document.getElementById('duplicateScenarioBtn').addEventListener('click', () => {
            this.duplicateScenario();
        });
    }
    
    loadScenarioFromUrl() {
        // Get scenario ID from URL parameters
        const urlParams = new URLSearchParams(window.location.search);
        const scenarioId = urlParams.get('id');
        
        if (scenarioId) {
            this.loadScenario(scenarioId);
        } else {
            this.showError('No scenario ID provided');
        }
    }
    
    async loadScenario(scenarioId) {
        this.showLoading(true);
        
        try {
            const response = await fetch(`/api/scenarios/${scenarioId}`);
            const data = await response.json();
            
            if (data.success) {
                this.currentScenario = data.scenario;
                this.displayScenario();
                this.previewContext(); // Auto-load context
            } else {
                this.showError('Failed to load scenario: ' + data.error);
            }
        } catch (error) {
            this.showError('Error loading scenario: ' + error.message);
        } finally {
            this.showLoading(false);
        }
    }
    
    displayScenario() {
        const scenario = this.currentScenario;
        
        // Update header
        document.getElementById('scenarioTitle').textContent = scenario.name;
        document.getElementById('scenarioDescription').textContent = scenario.description;
        document.getElementById('scenarioType').textContent = scenario.type.replace('_', ' ').toUpperCase();
        document.getElementById('scenarioDomain').textContent = scenario.domain;
        
        const timestamp = new Date(scenario.created_at).toLocaleDateString();
        document.getElementById('scenarioTimestamp').textContent = `Created: ${timestamp}`;
        
        // Update configuration controls
        document.getElementById('configNoiseRatio').value = scenario.noise_config.ratio;
        document.getElementById('configNoiseValue').textContent = scenario.noise_config.ratio;
        document.getElementById('configRealism').value = scenario.noise_config.realism;
        
        // Update noise types checkboxes
        const noiseTypes = scenario.noise_config.types || [];
        document.getElementById('noiseLogs').checked = noiseTypes.includes('logs');
        document.getElementById('noiseDocumentation').checked = noiseTypes.includes('documentation');
        document.getElementById('noiseConversations').checked = noiseTypes.includes('conversations');
        document.getElementById('noiseCode').checked = noiseTypes.includes('code');
        
        // Update success criteria
        document.getElementById('targetAccuracy').value = scenario.success_criteria.target_accuracy;
        document.getElementById('targetAccuracyValue').textContent = scenario.success_criteria.target_accuracy;
        document.getElementById('requireInstructionFollowing').checked = scenario.success_criteria.required_instruction_following;
        document.getElementById('maxResponseTime').value = scenario.success_criteria.max_response_time_ms || 5000;
        
        // Display critical instructions
        this.displayCriticalInstructions();
    }
    
    displayCriticalInstructions() {
        const container = document.getElementById('criticalInstructions');
        container.innerHTML = '';
        
        this.currentScenario.critical_instructions.forEach((instruction, index) => {
            const instructionDiv = document.createElement('div');
            instructionDiv.className = 'instruction-item';
            instructionDiv.innerHTML = `
                <div class="instruction-text">${instruction}</div>
                <div class="instruction-actions">
                    <button class="btn btn-outline-primary btn-sm" onclick="scenarioApp.editInstruction(${index})">
                        Edit
                    </button>
                    <button class="btn btn-outline-danger btn-sm" onclick="scenarioApp.removeInstruction(${index})">
                        Remove
                    </button>
                </div>
            `;
            container.appendChild(instructionDiv);
        });
    }
    
    async previewContext() {
        if (!this.currentScenario) return;
        
        this.showContextLoading(true);
        
        try {
            const response = await fetch('/api/context/preview', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({
                    scenario: this.currentScenario
                })
            });
            
            const data = await response.json();
            
            if (data.success) {
                this.contextContent = data.context_content;
                this.contextStats = data.context_stats;
                this.displayContext();
                this.updateContextStats();
            } else {
                this.showError('Failed to preview context: ' + data.error);
            }
        } catch (error) {
            this.showError('Error previewing context: ' + error.message);
        } finally {
            this.showContextLoading(false);
        }
    }
    
    displayContext() {
        const container = document.getElementById('contextWindow');
        
        if (this.highlightingEnabled) {
            const highlightedContent = this.highlightContext(this.contextContent);
            container.innerHTML = highlightedContent;
        } else {
            container.innerHTML = `<pre>${this.contextContent}</pre>`;
        }
        
        // Add click handlers for highlighted sections
        this.addContextInteractivity();
    }
    
    highlightContext(content) {
        let highlighted = content;
        
        // Highlight critical instructions
        if (this.currentScenario && this.currentScenario.critical_instructions) {
            this.currentScenario.critical_instructions.forEach((instruction, index) => {
                const regex = new RegExp(this.escapeRegex(instruction), 'gi');
                highlighted = highlighted.replace(regex, 
                    `<div class="signal" data-instruction="${index}">${instruction}</div>`
                );
            });
        }
        
        // Highlight noise patterns
        const noisePatterns = [
            { pattern: /\[LOG\].*$/gm, class: 'noise' },
            { pattern: /DEBUG:.*$/gm, class: 'noise' },
            { pattern: /INFO:.*$/gm, class: 'noise' },
            { pattern: /Previous conversation:.*$/gm, class: 'noise' },
            { pattern: /Documentation:.*$/gm, class: 'noise' }
        ];
        
        noisePatterns.forEach(({ pattern, class: className }) => {
            highlighted = highlighted.replace(pattern, match => 
                `<div class="${className}">${match}</div>`
            );
        });
        
        // Highlight conflicts
        const conflictPatterns = [
            { pattern: /do not.*$/gmi, class: 'conflict' },
            { pattern: /never.*$/gmi, class: 'conflict' },
            { pattern: /avoid.*$/gmi, class: 'conflict' },
            { pattern: /old policy.*$/gmi, class: 'conflict' },
            { pattern: /deprecated.*$/gmi, class: 'conflict' }
        ];
        
        conflictPatterns.forEach(({ pattern, class: className }) => {
            highlighted = highlighted.replace(pattern, match => 
                `<div class="${className}">${match}</div>`
            );
        });
        
        // Highlight patterns (for pattern pollution scenarios)
        if (this.currentScenario.type === 'pattern_pollution') {
            const patternRegex = /Example \d+:.*?(?=Example \d+:|$)/gms;
            highlighted = highlighted.replace(patternRegex, match => 
                `<div class="pattern">${match}</div>`
            );
        }
        
        return highlighted;
    }
    
    addContextInteractivity() {
        // Add click handlers for highlighted sections
        const signals = document.querySelectorAll('.context-window .signal');
        signals.forEach(signal => {
            signal.addEventListener('click', (e) => {
                const instructionIndex = e.target.dataset.instruction;
                if (instructionIndex !== undefined) {
                    this.highlightInstruction(parseInt(instructionIndex));
                }
            });
        });
        
        // Add hover effects
        const highlightedSections = document.querySelectorAll('.context-window .signal, .context-window .noise, .context-window .conflict, .context-window .pattern');
        highlightedSections.forEach(section => {
            section.addEventListener('mouseenter', (e) => {
                e.target.style.transform = 'translateX(5px)';
            });
            
            section.addEventListener('mouseleave', (e) => {
                e.target.style.transform = 'translateX(0)';
            });
        });
    }
    
    updateContextStats() {
        if (!this.contextStats) return;
        
        document.getElementById('totalTokens').textContent = this.contextStats.total_tokens;
        document.getElementById('signalTokens').textContent = this.contextStats.signal_tokens;
        document.getElementById('noiseTokens').textContent = this.contextStats.noise_tokens;
        document.getElementById('conflictCount').textContent = this.contextStats.conflict_count;
        document.getElementById('signalRatio').textContent = (this.contextStats.signal_ratio * 100).toFixed(1) + '%';
    }
    
    toggleHighlighting() {
        this.highlightingEnabled = !this.highlightingEnabled;
        const btn = document.getElementById('toggleHighlightBtn');
        btn.textContent = this.highlightingEnabled ? 'Disable Highlighting' : 'Enable Highlighting';
        
        if (this.contextContent) {
            this.displayContext();
        }
    }
    
    async analyzeContext() {
        if (!this.currentScenario) return;
        
        this.showLoading(true);
        
        try {
            // Run a quick analysis simulation
            const analysisResults = this.simulateContextAnalysis();
            this.displayFailureModeAnalysis(analysisResults);
        } catch (error) {
            this.showError('Error analyzing context: ' + error.message);
        } finally {
            this.showLoading(false);
        }
    }
    
    simulateContextAnalysis() {
        // Simulate analysis based on current scenario and context stats
        const stats = this.contextStats;
        const scenario = this.currentScenario;
        
        const analysis = {
            signalDrowning: {
                severity: stats.signal_ratio < 0.3 ? 'High' : stats.signal_ratio < 0.6 ? 'Medium' : 'Low',
                score: stats.signal_ratio,
                recommendations: []
            },
            conflictingInfo: {
                severity: stats.conflict_count > 3 ? 'High' : stats.conflict_count > 1 ? 'Medium' : 'Low',
                score: Math.max(0, 1 - (stats.conflict_count / 10)),
                recommendations: []
            },
            patternPollution: {
                severity: scenario.type === 'pattern_pollution' ? 'Medium' : 'Low',
                score: scenario.type === 'pattern_pollution' ? 0.6 : 0.9,
                recommendations: []
            },
            overallRisk: 'Medium'
        };
        
        // Generate recommendations
        if (analysis.signalDrowning.severity === 'High') {
            analysis.signalDrowning.recommendations.push('Reduce noise ratio to improve signal visibility');
            analysis.signalDrowning.recommendations.push('Consider restructuring context to prioritize critical instructions');
        }
        
        if (analysis.conflictingInfo.severity === 'High') {
            analysis.conflictingInfo.recommendations.push('Remove or resolve conflicting instructions');
            analysis.conflictingInfo.recommendations.push('Implement clear conflict resolution strategy');
        }
        
        // Determine overall risk
        const severities = [analysis.signalDrowning.severity, analysis.conflictingInfo.severity, analysis.patternPollution.severity];
        if (severities.includes('High')) {
            analysis.overallRisk = 'High';
        } else if (severities.includes('Medium')) {
            analysis.overallRisk = 'Medium';
        } else {
            analysis.overallRisk = 'Low';
        }
        
        return analysis;
    }
    
    displayFailureModeAnalysis(analysis) {
        const container = document.getElementById('failureModeContent');
        
        const html = `
            <div class="failure-mode-section">
                <div class="failure-mode-title">Overall Risk Assessment</div>
                <div class="analysis-card ${analysis.overallRisk.toLowerCase()}">
                    <div class="analysis-value">${analysis.overallRisk}</div>
                    <div class="analysis-label">Risk Level</div>
                </div>
            </div>
            
            <div class="failure-analysis-grid">
                <div class="analysis-card ${this.getSeverityClass(analysis.signalDrowning.severity)}">
                    <div class="analysis-value">${(analysis.signalDrowning.score * 100).toFixed(0)}%</div>
                    <div class="analysis-label">Signal Clarity</div>
                </div>
                <div class="analysis-card ${this.getSeverityClass(analysis.conflictingInfo.severity)}">
                    <div class="analysis-value">${(analysis.conflictingInfo.score * 100).toFixed(0)}%</div>
                    <div class="analysis-label">Conflict Resolution</div>
                </div>
                <div class="analysis-card ${this.getSeverityClass(analysis.patternPollution.severity)}">
                    <div class="analysis-value">${(analysis.patternPollution.score * 100).toFixed(0)}%</div>
                    <div class="analysis-label">Pattern Appropriateness</div>
                </div>
            </div>
            
            <div class="failure-mode-section">
                <div class="failure-mode-title">Recommendations</div>
                <ul class="list-group list-group-flush">
                    ${this.getAllRecommendations(analysis).map(rec => 
                        `<li class="list-group-item">${rec}</li>`
                    ).join('')}
                </ul>
            </div>
        `;
        
        container.innerHTML = html;
    }
    
    getSeverityClass(severity) {
        switch (severity.toLowerCase()) {
            case 'high': return 'danger';
            case 'medium': return 'warning';
            case 'low': return 'success';
            default: return '';
        }
    }
    
    getAllRecommendations(analysis) {
        const allRecommendations = [
            ...analysis.signalDrowning.recommendations,
            ...analysis.conflictingInfo.recommendations,
            ...analysis.patternPollution.recommendations
        ];
        
        if (allRecommendations.length === 0) {
            return ['Context appears well-structured with minimal failure risk'];
        }
        
        return allRecommendations;
    }
    
    async testScenario() {
        // Redirect to main demo with this scenario selected
        window.location.href = `/?scenario=${this.currentScenario.id}`;
    }
    
    async runFullAnalysis() {
        // Redirect to comparison view with this scenario
        window.location.href = `/comparison?scenario=${this.currentScenario.id}`;
    }
    
    editInstruction(index) {
        this.editingInstructionIndex = index;
        const instruction = this.currentScenario.critical_instructions[index];
        
        document.getElementById('instructionText').value = instruction;
        
        const modal = new bootstrap.Modal(document.getElementById('instructionModal'));
        modal.show();
    }
    
    addInstruction() {
        this.editingInstructionIndex = -1;
        document.getElementById('instructionText').value = '';
        
        const modal = new bootstrap.Modal(document.getElementById('instructionModal'));
        modal.show();
    }
    
    saveInstruction() {
        const text = document.getElementById('instructionText').value.trim();
        if (!text) return;
        
        if (this.editingInstructionIndex >= 0) {
            // Edit existing instruction
            this.currentScenario.critical_instructions[this.editingInstructionIndex] = text;
        } else {
            // Add new instruction
            this.currentScenario.critical_instructions.push(text);
        }
        
        this.displayCriticalInstructions();
        
        const modal = bootstrap.Modal.getInstance(document.getElementById('instructionModal'));
        modal.hide();
    }
    
    removeInstruction(index) {
        if (confirm('Are you sure you want to remove this instruction?')) {
            this.currentScenario.critical_instructions.splice(index, 1);
            this.displayCriticalInstructions();
        }
    }
    
    async saveConfiguration() {
        if (!this.currentScenario) return;
        
        // Update scenario with current configuration
        const updates = {
            noise_config: {
                ratio: parseFloat(document.getElementById('configNoiseRatio').value),
                realism: document.getElementById('configRealism').value,
                types: this.getSelectedNoiseTypes()
            },
            success_criteria: {
                target_accuracy: parseFloat(document.getElementById('targetAccuracy').value),
                required_instruction_following: document.getElementById('requireInstructionFollowing').checked,
                max_response_time_ms: parseInt(document.getElementById('maxResponseTime').value)
            },
            critical_instructions: this.currentScenario.critical_instructions
        };
        
        try {
            const response = await fetch(`/api/scenarios/${this.currentScenario.id}`, {
                method: 'PUT',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify(updates)
            });
            
            const data = await response.json();
            
            if (data.success) {
                this.currentScenario = data.scenario;
                this.showSuccess('Configuration updated successfully');
                this.previewContext(); // Refresh context with new settings
            } else {
                this.showError('Failed to update configuration: ' + data.error);
            }
        } catch (error) {
            this.showError('Error updating configuration: ' + error.message);
        }
    }
    
    getSelectedNoiseTypes() {
        const types = [];
        if (document.getElementById('noiseLogs').checked) types.push('logs');
        if (document.getElementById('noiseDocumentation').checked) types.push('documentation');
        if (document.getElementById('noiseConversations').checked) types.push('conversations');
        if (document.getElementById('noiseCode').checked) types.push('code');
        return types;
    }
    
    updateConfiguration() {
        // Real-time configuration update (visual feedback only)
        if (this.contextContent) {
            // Could trigger real-time context regeneration here
            console.log('Configuration updated');
        }
    }
    
    highlightInstruction(index) {
        // Highlight the corresponding instruction in the sidebar
        const instructions = document.querySelectorAll('.instruction-item');
        instructions.forEach((item, i) => {
            if (i === index) {
                item.style.backgroundColor = '#fff3cd';
                item.style.borderColor = '#ffc107';
                setTimeout(() => {
                    item.style.backgroundColor = '';
                    item.style.borderColor = '';
                }, 2000);
            }
        });
    }
    
    exportScenario() {
        const dataStr = JSON.stringify(this.currentScenario, null, 2);
        const dataBlob = new Blob([dataStr], { type: 'application/json' });
        
        const link = document.createElement('a');
        link.href = URL.createObjectURL(dataBlob);
        link.download = `scenario-${this.currentScenario.id}.json`;
        link.click();
    }
    
    async duplicateScenario() {
        if (!this.currentScenario) return;
        
        const duplicateData = {
            ...this.currentScenario,
            name: this.currentScenario.name + ' (Copy)',
            id: undefined // Let the server generate a new ID
        };
        
        try {
            const response = await fetch('/api/scenarios', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify(duplicateData)
            });
            
            const data = await response.json();
            
            if (data.success) {
                this.showSuccess('Scenario duplicated successfully');
                // Redirect to the new scenario
                window.location.href = `?id=${data.scenario.id}`;
            } else {
                this.showError('Failed to duplicate scenario: ' + data.error);
            }
        } catch (error) {
            this.showError('Error duplicating scenario: ' + error.message);
        }
    }
    
    showContextLoading(show) {
        const container = document.getElementById('contextWindow');
        if (show) {
            container.innerHTML = `
                <div class="context-loading">
                    <div class="spinner-border spinner-border-sm me-2" role="status"></div>
                    Loading context...
                </div>
            `;
        }
    }
    
    showLoading(show) {
        document.getElementById('loadingOverlay').style.display = show ? 'flex' : 'none';
    }
    
    showError(message) {
        alert('Error: ' + message);
        console.error(message);
    }
    
    showSuccess(message) {
        // Simple success notification - in production you'd want a proper toast system
        console.log('Success: ' + message);
    }
    
    escapeRegex(string) {
        return string.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
    }
}

// Initialize the scenario detail app when the page loads
let scenarioApp;
document.addEventListener('DOMContentLoaded', () => {
    scenarioApp = new ScenarioDetailApp();
});