#!/usr/bin/env python3
"""
Comprehensive testing script for AI Context Failure Simulator.
This script runs through all major functionalities and generates a test report.
"""

import subprocess
import json
import time
import sys
from pathlib import Path
from datetime import datetime

class TestRunner:
    def __init__(self):
        self.results = {
            "timestamp": datetime.now().isoformat(),
            "tests": {},
            "summary": {"passed": 0, "failed": 0, "skipped": 0}
        }
        
    def run_command(self, command, description, timeout=30):
        """Run a command and capture results."""
        print(f"\n🧪 Testing: {description}")
        print(f"Command: {command}")
        
        try:
            result = subprocess.run(
                command.split(),
                capture_output=True,
                text=True,
                timeout=timeout
            )
            
            success = result.returncode == 0
            
            self.results["tests"][description] = {
                "command": command,
                "success": success,
                "stdout": result.stdout,
                "stderr": result.stderr,
                "return_code": result.returncode
            }
            
            if success:
                print("✅ PASSED")
                self.results["summary"]["passed"] += 1
            else:
                print("❌ FAILED")
                print(f"Error: {result.stderr}")
                self.results["summary"]["failed"] += 1
                
            return success
            
        except subprocess.TimeoutExpired:
            print("⏰ TIMEOUT")
            self.results["tests"][description] = {
                "command": command,
                "success": False,
                "error": "Timeout expired",
                "return_code": -1
            }
            self.results["summary"]["failed"] += 1
            return False
            
        except Exception as e:
            print(f"💥 ERROR: {e}")
            self.results["tests"][description] = {
                "command": command,
                "success": False,
                "error": str(e),
                "return_code": -1
            }
            self.results["summary"]["failed"] += 1
            return False

    def test_system_health(self):
        """Test basic system health and configuration."""
        print("\n" + "="*60)
        print("🏥 SYSTEM HEALTH TESTS")
        print("="*60)
        
        self.run_command(
            "python -m src.ai_context_simulator.cli validate-config",
            "System Configuration Validation"
        )

    def test_usage_tracking(self):
        """Test usage tracking functionality."""
        print("\n" + "="*60)
        print("📊 USAGE TRACKING TESTS")
        print("="*60)
        
        self.run_command(
            "python -m src.ai_context_simulator.cli usage-stats",
            "Usage Statistics Display"
        )
        
        self.run_command(
            "python -m src.ai_context_simulator.cli usage-report --days 7",
            "Usage Report Generation"
        )
        
        self.run_command(
            "python -m src.ai_context_simulator.cli cost-analysis --days 7",
            "Cost Analysis"
        )
        
        self.run_command(
            "python -m src.ai_context_simulator.cli performance-analysis --days 7",
            "Performance Analysis"
        )
        
        self.run_command(
            "python -m src.ai_context_simulator.cli export-usage --days 7 --output test_usage.json --format json",
            "Usage Data Export (JSON)"
        )

    def test_scenario_management(self):
        """Test scenario creation and management."""
        print("\n" + "="*60)
        print("🎭 SCENARIO MANAGEMENT TESTS")
        print("="*60)
        
        self.run_command(
            "python -m src.ai_context_simulator.cli list-scenarios",
            "List Existing Scenarios"
        )
        
        # Create test scenarios
        scenarios = [
            {
                "command": 'python -m src.ai_context_simulator.cli create-scenario --scenario-type signal_drowning --name "Test Signal Drowning Auto" --description "Automated test scenario" --instructions "Follow the main instruction" --noise-ratio 0.6',
                "description": "Create Signal Drowning Scenario"
            },
            {
                "command": 'python -m src.ai_context_simulator.cli create-scenario --scenario-type conflicting_information --name "Test Conflicting Auto" --description "Automated conflict test" --instructions "Follow instruction A" --instructions "Follow instruction B" --noise-ratio 0.3',
                "description": "Create Conflicting Information Scenario"
            },
            {
                "command": 'python -m src.ai_context_simulator.cli create-scenario --scenario-type pattern_pollution --name "Test Pattern Auto" --description "Automated pattern test" --instructions "Apply appropriate patterns" --noise-ratio 0.5',
                "description": "Create Pattern Pollution Scenario"
            }
        ]
        
        for scenario in scenarios:
            self.run_command(scenario["command"], scenario["description"])
        
        # List scenarios again to verify creation
        self.run_command(
            "python -m src.ai_context_simulator.cli list-scenarios",
            "Verify Scenario Creation"
        )

    def test_vector_database(self):
        """Test vector database integration."""
        print("\n" + "="*60)
        print("🗄️ VECTOR DATABASE TESTS")
        print("="*60)
        
        self.run_command(
            "python -m pytest tests/test_vector_db_integration.py -v",
            "Vector Database Integration Tests"
        )
        
        self.run_command(
            "python -m pytest tests/test_retrieval_strategies.py -v",
            "Retrieval Strategies Tests"
        )

    def test_core_functionality(self):
        """Test core simulation functionality."""
        print("\n" + "="*60)
        print("⚙️ CORE FUNCTIONALITY TESTS")
        print("="*60)
        
        test_modules = [
            "tests/test_scenario_manager.py",
            "tests/test_signal_drowning.py", 
            "tests/test_conflicting_info.py",
            "tests/test_pattern_pollution.py",
            "tests/test_models.py"
        ]
        
        for module in test_modules:
            self.run_command(
                f"python -m pytest {module} -v",
                f"Test {module.split('/')[-1]}"
            )

    def test_web_interface(self):
        """Test web interface (basic startup test)."""
        print("\n" + "="*60)
        print("🌐 WEB INTERFACE TESTS")
        print("="*60)
        
        self.run_command(
            "python -m pytest tests/test_web_interface.py -v",
            "Web Interface Unit Tests"
        )

    def test_batch_processing(self):
        """Test batch processing capabilities."""
        print("\n" + "="*60)
        print("📦 BATCH PROCESSING TESTS")
        print("="*60)
        
        # Create a simple batch config for testing
        batch_config = {
            "description": "Automated test batch",
            "experiments": []  # Empty for now since we need actual scenario IDs
        }
        
        with open("test_batch_config.json", "w") as f:
            json.dump(batch_config, f, indent=2)
        
        self.run_command(
            "python -m src.ai_context_simulator.cli create-batch-template test_template.json",
            "Create Batch Template"
        )

    def generate_report(self):
        """Generate final test report."""
        print("\n" + "="*60)
        print("📋 TEST REPORT")
        print("="*60)
        
        total_tests = sum(self.results["summary"].values())
        passed = self.results["summary"]["passed"]
        failed = self.results["summary"]["failed"]
        
        print(f"Total Tests: {total_tests}")
        print(f"✅ Passed: {passed}")
        print(f"❌ Failed: {failed}")
        print(f"📊 Success Rate: {(passed/total_tests)*100:.1f}%" if total_tests > 0 else "No tests run")
        
        # Save detailed report
        report_file = f"test_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(report_file, "w") as f:
            json.dump(self.results, f, indent=2)
        
        print(f"\n📄 Detailed report saved to: {report_file}")
        
        # Print failed tests
        if failed > 0:
            print("\n❌ FAILED TESTS:")
            for test_name, result in self.results["tests"].items():
                if not result["success"]:
                    print(f"  - {test_name}")
                    if "error" in result:
                        print(f"    Error: {result['error']}")
        
        return failed == 0

def main():
    """Run comprehensive tests."""
    print("🚀 AI Context Failure Simulator - Comprehensive Test Suite")
    print("=" * 80)
    
    runner = TestRunner()
    
    try:
        # Run all test categories
        runner.test_system_health()
        runner.test_usage_tracking()
        runner.test_scenario_management()
        runner.test_vector_database()
        runner.test_core_functionality()
        runner.test_web_interface()
        runner.test_batch_processing()
        
        # Generate final report
        success = runner.generate_report()
        
        if success:
            print("\n🎉 All tests passed! System is ready for use.")
            sys.exit(0)
        else:
            print("\n[WARNING] Some tests failed. Check the report for details.")
            sys.exit(1)
            
    except KeyboardInterrupt:
        print("\n\n⏹️ Tests interrupted by user")
        runner.generate_report()
        sys.exit(1)
    except Exception as e:
        print(f"\n💥 Test runner error: {e}")
        runner.generate_report()
        sys.exit(1)

if __name__ == "__main__":
    main()