#!/usr/bin/env python3
"""
Simple test script to validate core functionality.
"""

import subprocess
import sys

def run_command(command, description):
    """Run a command and show results."""
    print(f"\n=== {description} ===")
    print(f"Command: {command}")
    
    try:
        result = subprocess.run(command, shell=True, capture_output=True, text=True, timeout=30)
        
        if result.returncode == 0:
            print("[OK] PASSED")
            if result.stdout.strip():
                print("Output:")
                print(result.stdout.strip())
        else:
            print("[FAIL] FAILED")
            if result.stderr.strip():
                print("Error:")
                print(result.stderr.strip())
        
        return result.returncode == 0
        
    except subprocess.TimeoutExpired:
        print("[TIMEOUT] Command timed out")
        return False
    except Exception as e:
        print(f"[ERROR] {e}")
        return False

def main():
    """Run simple tests."""
    print("AI Context Failure Simulator - Simple Test Suite")
    print("=" * 60)
    
    tests = [
        ("python -m src.ai_context_simulator.cli validate-config", "System Configuration Validation"),
        ("python -m src.ai_context_simulator.cli usage-stats", "Usage Statistics Display"),
        ("python -m src.ai_context_simulator.cli usage-report --days 7", "Usage Report Generation"),
        ("python -m src.ai_context_simulator.cli cost-analysis --days 7", "Cost Analysis"),
        ("python -m src.ai_context_simulator.cli performance-analysis --days 7", "Performance Analysis"),
        ("python -m src.ai_context_simulator.cli list-scenarios", "List Scenarios"),
        ("python -m pytest tests/test_usage_tracking.py -v", "Usage Tracking Tests"),
        ("python -m pytest tests/test_vector_db_integration.py -v", "Vector DB Tests"),
    ]
    
    passed = 0
    failed = 0
    
    for command, description in tests:
        if run_command(command, description):
            passed += 1
        else:
            failed += 1
    
    print(f"\n" + "=" * 60)
    print(f"TEST SUMMARY")
    print(f"=" * 60)
    print(f"Total Tests: {passed + failed}")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")
    print(f"Success Rate: {(passed/(passed+failed)*100):.1f}%" if (passed+failed) > 0 else "0%")
    
    if failed == 0:
        print("\n[OK] All tests passed!")
        return 0
    else:
        print(f"\n[WARNING] {failed} tests failed")
        return 1

if __name__ == "__main__":
    sys.exit(main())