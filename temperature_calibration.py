"""
Temperature Sensor Calibration Module
======================================
Multi-point calibration with error budget analysis across
temperature and voltage corners.

Applications:
- Automotive temperature sensor validation (ISO 26262)
- ASIC on-chip temperature monitor calibration
- Industrial sensor characterization
- Error budget analysis across process/voltage/temperature (PVT) corners
"""

import numpy as np
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt


class TempCalibrator:
    """Multi-point temperature sensor calibration with corner analysis."""

    def __init__(self, sensor_type: str = "NTC"):
        """
        Args:
            sensor_type: Sensor type - "NTC", "PTC", "thermocouple", "bandgap"
        """
        self.sensor_type = sensor_type
        self.ref_temps = []
        self.ref_readings = []
        self.model = None
        self.model_coeffs = None
        self.residuals = None

    def add_reference_points(self, temps: list, readings: list):
        """
        Add calibration reference points.

        Args:
            temps: Reference temperatures in Celsius
            readings: Sensor readings (voltage, resistance, or raw ADC codes)
        """
        self.ref_temps = np.asarray(temps, dtype=np.float64)
        self.ref_readings = np.asarray(readings, dtype=np.float64)

    def fit_model(self, order: int = 3):
        """
        Fit polynomial calibration model.

        Args:
            order: Polynomial order (1=linear, 2=quadratic, 3=cubic)
        """
        self.model_coeffs = np.polyfit(self.ref_readings, self.ref_temps, order)
        self.model = np.poly1d(self.model_coeffs)

        # Compute residuals
        predicted = self.model(self.ref_readings)
        self.residuals = self.ref_temps - predicted

    def apply_calibration(self, raw_readings: np.ndarray) -> np.ndarray:
        """Apply calibration model to convert raw readings to temperature."""
        if self.model is None:
            raise ValueError("No model fitted. Call fit_model() first.")
        return self.model(raw_readings)

    def error_budget_analysis(self, voltage_corners: list = None,
                                temp_range: tuple = (-40, 125),
                                n_points: int = 100) -> dict:
        """
        Perform error budget analysis across voltage and temperature corners.

        Args:
            voltage_corners: Supply voltage corners [min, nominal, max]
            temp_range: Operating temperature range
            n_points: Number of evaluation points

        Returns:
            Error budget breakdown dictionary
        """
        if voltage_corners is None:
            voltage_corners = [3.0, 3.3, 3.6]

        temps = np.linspace(temp_range[0], temp_range[1], n_points)
        errors = {}

        # Calibration residual error
        cal_error = np.max(np.abs(self.residuals)) if self.residuals is not None else 0
        errors["calibration_residual_c"] = round(cal_error, 3)

        # Voltage sensitivity (assume 0.1 C/% supply variation)
        v_nom = voltage_corners[1]
        v_range = max(voltage_corners) - min(voltage_corners)
        v_sensitivity = 0.1 * (v_range / v_nom * 100)
        errors["voltage_sensitivity_c"] = round(v_sensitivity, 3)

        # Quantization error (assume 12-bit ADC, 3.3V ref)
        lsb = 3.3 / 4096
        # Temperature coefficient from calibration slope
        if self.model_coeffs is not None and len(self.model_coeffs) >= 2:
            sensitivity = abs(self.model_coeffs[-2])  # linear term
            quant_error = lsb * sensitivity / 2
        else:
            quant_error = 0.1
        errors["quantization_error_c"] = round(quant_error, 3)

        # Self-heating error (estimated)
        errors["self_heating_error_c"] = 0.05

        # Long-term drift (estimated per 1000 hours)
        errors["drift_per_1000h_c"] = 0.1

        # RSS total error
        component_errors = [v for k, v in errors.items() if k != "drift_per_1000h_c"]
        rss_total = np.sqrt(sum(e**2 for e in component_errors))
        errors["rss_total_error_c"] = round(rss_total, 3)

        # Worst-case total (arithmetic sum)
        errors["worst_case_total_c"] = round(sum(component_errors), 3)

        return errors

    def generate_report(self, save_path: str = None) -> str:
        """Generate calibration report as formatted text."""
        report_lines = [
            "=" * 60,
            "TEMPERATURE SENSOR CALIBRATION REPORT",
            "=" * 60,
            f"Sensor Type: {self.sensor_type}",
            f"Calibration Points: {len(self.ref_temps)}",
            f"Temperature Range: {self.ref_temps.min():.1f} to {self.ref_temps.max():.1f} C",
            f"Model Order: {len(self.model_coeffs) - 1}" if self.model_coeffs is not None else "",
            "",
            "Reference Data:",
        ]

        for t, r in zip(self.ref_temps, self.ref_readings):
            pred = self.model(r) if self.model else 0
            err = t - pred
            report_lines.append(f"  {t:8.1f} C  ->  {r:8.4f} V  (error: {err:+.3f} C)")

        if self.residuals is not None:
            report_lines.extend([
                "",
                f"Max Residual Error: {np.max(np.abs(self.residuals)):.4f} C",
                f"RMS Residual Error: {np.sqrt(np.mean(self.residuals**2)):.4f} C",
            ])

        errors = self.error_budget_analysis()
        report_lines.extend([
            "",
            "Error Budget Analysis:",
        ])
        for k, v in errors.items():
            report_lines.append(f"  {k}: {v} C")

        report = "\n".join(report_lines)

        if save_path:
            with open(save_path, 'w') as f:
                f.write(report)

        return report

    def plot_calibration(self, title: str = "Sensor Calibration", save_path: str = None):
        """Plot calibration curve, residuals, and error budget."""
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        # Calibration curve
        ax1 = axes[0]
        readings_fine = np.linspace(self.ref_readings.min(), self.ref_readings.max(), 200)
        ax1.plot(readings_fine, self.model(readings_fine), '-', color='#2E86C1', label='Model')
        ax1.plot(self.ref_readings, self.ref_temps, 'ro', markersize=8, label='Reference')
        ax1.set_xlabel('Sensor Reading (V)')
        ax1.set_ylabel('Temperature (C)')
        ax1.set_title('Calibration Curve')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # Residuals
        ax2 = axes[1]
        ax2.stem(self.ref_temps, self.residuals, linefmt='#E74C3C', markerfmt='ro', basefmt='gray')
        ax2.axhline(y=0, color='gray', linestyle='-', alpha=0.5)
        ax2.set_xlabel('Temperature (C)')
        ax2.set_ylabel('Residual Error (C)')
        ax2.set_title('Calibration Residuals')
        ax2.grid(True, alpha=0.3)

        # Error budget
        ax3 = axes[2]
        errors = self.error_budget_analysis()
        budget_items = {k: v for k, v in errors.items()
                        if k not in ['rss_total_error_c', 'worst_case_total_c']}
        bars = ax3.barh(list(budget_items.keys()), list(budget_items.values()),
                        color='#2E86C1', alpha=0.7)
        ax3.set_xlabel('Error (C)')
        ax3.set_title('Error Budget Breakdown')
        ax3.grid(True, alpha=0.3, axis='x')

        plt.suptitle(title, fontsize=14, fontweight='bold')
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.show()


if __name__ == "__main__":
    print("=== Temperature Sensor Calibration Demo ===\n")

    cal = TempCalibrator(sensor_type="NTC")
    cal.add_reference_points(
        temps=[-40, -20, 0, 25, 50, 85, 105, 125],
        readings=[2.8, 2.5, 2.1, 1.65, 1.2, 0.7, 0.45, 0.25]
    )

    cal.fit_model(order=3)

    # Print report
    report = cal.generate_report()
    print(report)

    # Plot
    cal.plot_calibration("NTC Thermistor Calibration - Automotive Grade")
