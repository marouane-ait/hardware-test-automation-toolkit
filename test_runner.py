"""
Automated Test Runner
======================
Configurable test sequence execution with pass/fail criteria,
measurement logging, and engineering report generation.

Designed for hardware test bench automation workflows.
"""

import time
import json
import numpy as np
from dataclasses import dataclass, field, asdict
from datetime import datetime


@dataclass
class TestSpec:
    """Specification for a single test case."""
    name: str
    description: str
    measurement_type: str  # "voltage", "frequency", "resistance", "timing"
    nominal: float
    tolerance_pct: float = 5.0
    tolerance_abs: float = None
    unit: str = ""
    channel: str = ""


@dataclass
class TestResult:
    """Result of a single test execution."""
    spec: TestSpec
    measured: float
    passed: bool
    error_pct: float
    timestamp: str = ""
    notes: str = ""


class TestRunner:
    """Execute automated test sequences and generate reports."""

    def __init__(self, dut_name: str = "DUT", operator: str = "Auto"):
        self.dut_name = dut_name
        self.operator = operator
        self.test_specs = []
        self.results = []
        self.start_time = None

    def add_test(self, spec: TestSpec):
        """Add a test specification to the sequence."""
        self.test_specs.append(spec)

    def load_test_suite(self, suite_name: str = "power_rail_validation"):
        """Load a predefined test suite."""
        suites = {
            "power_rail_validation": [
                TestSpec("VDD_3V3", "3.3V main rail", "voltage", 3.3, 3.0, unit="V"),
                TestSpec("VDD_1V8", "1.8V core rail", "voltage", 1.8, 3.0, unit="V"),
                TestSpec("VDD_1V2", "1.2V FPGA core", "voltage", 1.2, 5.0, unit="V"),
                TestSpec("VDD_5V0", "5V input rail", "voltage", 5.0, 2.0, unit="V"),
                TestSpec("VREF", "ADC reference", "voltage", 2.048, 0.5, unit="V"),
            ],
            "clock_validation": [
                TestSpec("CLK_25MHz", "25 MHz oscillator", "frequency", 25e6, 0.01, unit="Hz"),
                TestSpec("CLK_100MHz", "100 MHz PLL output", "frequency", 100e6, 0.005, unit="Hz"),
                TestSpec("CLK_JITTER", "Clock jitter", "timing", 50e-12, 20.0, unit="s"),
            ],
            "signal_integrity": [
                TestSpec("RISE_TIME_CLK", "Clock rise time", "timing", 1e-9, 20.0, unit="s"),
                TestSpec("FALL_TIME_CLK", "Clock fall time", "timing", 1e-9, 20.0, unit="s"),
                TestSpec("OVERSHOOT", "Signal overshoot", "voltage", 0.0, tolerance_abs=0.33, unit="V"),
                TestSpec("IMPEDANCE_50", "Trace impedance", "resistance", 50.0, 10.0, unit="Ohm"),
            ],
        }

        if suite_name in suites:
            self.test_specs.extend(suites[suite_name])
        else:
            raise ValueError(f"Unknown suite: {suite_name}. Available: {list(suites.keys())}")

    def execute(self, measurement_func=None):
        """
        Execute all test specifications.

        Args:
            measurement_func: Callable(spec) -> float. If None, uses simulated values.
        """
        self.start_time = datetime.now()
        self.results = []

        for spec in self.test_specs:
            if measurement_func:
                measured = measurement_func(spec)
            else:
                # Simulate measurement with realistic variation
                error = np.random.normal(0, spec.nominal * 0.01)
                measured = spec.nominal + error

            # Check pass/fail
            if spec.tolerance_abs is not None:
                error_abs = abs(measured - spec.nominal)
                passed = error_abs <= spec.tolerance_abs
                error_pct = (error_abs / spec.nominal * 100) if spec.nominal != 0 else 0
            else:
                error_pct = abs(measured - spec.nominal) / spec.nominal * 100
                passed = error_pct <= spec.tolerance_pct

            result = TestResult(
                spec=spec,
                measured=round(measured, 6),
                passed=passed,
                error_pct=round(error_pct, 4),
                timestamp=datetime.now().isoformat()
            )
            self.results.append(result)

    def get_summary(self) -> dict:
        """Get test execution summary."""
        total = len(self.results)
        passed = sum(1 for r in self.results if r.passed)
        failed = total - passed

        return {
            "dut": self.dut_name,
            "operator": self.operator,
            "date": self.start_time.isoformat() if self.start_time else "",
            "total_tests": total,
            "passed": passed,
            "failed": failed,
            "pass_rate_pct": round(passed / total * 100, 1) if total > 0 else 0,
            "overall_result": "PASS" if failed == 0 else "FAIL"
        }

    def generate_report(self, save_path: str = None) -> str:
        """Generate engineering test report."""
        summary = self.get_summary()

        lines = [
            "=" * 70,
            "HARDWARE VALIDATION TEST REPORT",
            "=" * 70,
            f"DUT: {summary['dut']}",
            f"Operator: {summary['operator']}",
            f"Date: {summary['date']}",
            f"Overall Result: {summary['overall_result']}",
            f"Pass Rate: {summary['pass_rate_pct']}% ({summary['passed']}/{summary['total_tests']})",
            "",
            "-" * 70,
            f"{'Test Name':<20} {'Nominal':>12} {'Measured':>12} {'Error%':>8} {'Result':>8}",
            "-" * 70,
        ]

        for r in self.results:
            status = "PASS" if r.passed else "FAIL"
            marker = "  " if r.passed else "**"
            lines.append(
                f"{marker}{r.spec.name:<18} {r.spec.nominal:>12.6f} "
                f"{r.measured:>12.6f} {r.error_pct:>7.3f}% {status:>8}"
            )

        lines.extend([
            "-" * 70,
            "",
            "Failed Tests:" if any(not r.passed for r in self.results) else "All tests PASSED.",
        ])

        for r in self.results:
            if not r.passed:
                lines.append(
                    f"  - {r.spec.name}: measured {r.measured} {r.spec.unit}, "
                    f"expected {r.spec.nominal} +/-{r.spec.tolerance_pct}%"
                )

        lines.append("\n" + "=" * 70)
        report = "\n".join(lines)

        if save_path:
            with open(save_path, 'w') as f:
                f.write(report)

        return report

    def export_json(self, save_path: str):
        """Export results as JSON for data pipeline integration."""
        data = {
            "summary": self.get_summary(),
            "results": [
                {
                    "name": r.spec.name,
                    "description": r.spec.description,
                    "nominal": r.spec.nominal,
                    "measured": r.measured,
                    "unit": r.spec.unit,
                    "error_pct": r.error_pct,
                    "tolerance_pct": r.spec.tolerance_pct,
                    "passed": r.passed,
                    "timestamp": r.timestamp
                }
                for r in self.results
            ]
        }
        with open(save_path, 'w') as f:
            json.dump(data, f, indent=2)


if __name__ == "__main__":
    print("=== Automated Test Runner Demo ===\n")

    runner = TestRunner(dut_name="PCB Rev B - Power Board", operator="Marouane")
    runner.load_test_suite("power_rail_validation")
    runner.load_test_suite("signal_integrity")

    runner.execute()

    report = runner.generate_report()
    print(report)

    summary = runner.get_summary()
    print(f"\nOverall: {summary['overall_result']} "
          f"({summary['passed']}/{summary['total_tests']} passed)")
