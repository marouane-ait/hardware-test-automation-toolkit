"""
MEMS IMU Calibration Module
=============================
Calibration routines for MEMS accelerometers and gyroscopes including
bias estimation, scale factor correction, and cross-axis compensation.

Applications:
- MEMS sensor characterization for automotive ADAS
- Inertial measurement unit (IMU) testing
- Sensor error budget analysis across temperature corners
"""

import numpy as np
from scipy.optimize import least_squares
import matplotlib.pyplot as plt


class MEMSCalibrator:
    """Calibrate MEMS accelerometer/gyroscope with 6-position method."""

    GRAVITY = 9.80665  # m/s^2

    def __init__(self, sensor_type: str = "accelerometer"):
        """
        Args:
            sensor_type: "accelerometer" or "gyroscope"
        """
        self.sensor_type = sensor_type
        self.raw_data = {}
        self.bias = np.zeros(3)
        self.scale_factor = np.ones(3)
        self.cross_axis = np.eye(3)
        self.calibration_matrix = None

    def load_static_measurements(self, positions: dict):
        """
        Load 6-position static measurements for accelerometer calibration.

        Args:
            positions: Dict with keys '+x', '-x', '+y', '-y', '+z', '-z'
                       Each value is array of [ax, ay, az] in raw units
        """
        self.raw_data = {k: np.asarray(v) for k, v in positions.items()}

    def generate_test_data(self, bias: np.ndarray = None,
                            scale_error: np.ndarray = None,
                            noise_rms: float = 0.01):
        """
        Generate synthetic 6-position test data with known errors.

        Args:
            bias: 3-element bias vector in m/s^2
            scale_error: 3-element fractional scale factor error
            noise_rms: Measurement noise RMS in m/s^2
        """
        if bias is None:
            bias = np.array([0.05, -0.03, 0.08])
        if scale_error is None:
            scale_error = np.array([0.002, -0.001, 0.003])

        g = self.GRAVITY
        ideal_positions = {
            '+x': np.array([g, 0, 0]),
            '-x': np.array([-g, 0, 0]),
            '+y': np.array([0, g, 0]),
            '-y': np.array([0, -g, 0]),
            '+z': np.array([0, 0, g]),
            '-z': np.array([0, 0, -g]),
        }

        self.raw_data = {}
        for pos, ideal in ideal_positions.items():
            measured = ideal * (1 + scale_error) + bias
            noise = np.random.normal(0, noise_rms, 3)
            self.raw_data[pos] = measured + noise

    def calibrate_six_position(self) -> dict:
        """
        Perform 6-position accelerometer calibration.
        Estimates bias, scale factor, and cross-axis sensitivity.
        """
        g = self.GRAVITY

        # Estimate bias from opposing positions
        for i, axis in enumerate(['x', 'y', 'z']):
            plus = self.raw_data[f'+{axis}']
            minus = self.raw_data[f'-{axis}']
            self.bias[i] = (plus[i] + minus[i]) / 2.0
            self.scale_factor[i] = (plus[i] - minus[i]) / (2.0 * g)

        # Cross-axis estimation
        for i, axis in enumerate(['x', 'y', 'z']):
            plus = self.raw_data[f'+{axis}']
            minus = self.raw_data[f'-{axis}']
            for j in range(3):
                if i != j:
                    self.cross_axis[j, i] = (plus[j] + minus[j]) / (2.0 * g)

        # Build calibration matrix
        self.calibration_matrix = np.linalg.inv(
            np.diag(self.scale_factor) + self.cross_axis - np.eye(3)
        )

        return {
            "bias_x": round(self.bias[0], 6),
            "bias_y": round(self.bias[1], 6),
            "bias_z": round(self.bias[2], 6),
            "scale_x": round(self.scale_factor[0], 6),
            "scale_y": round(self.scale_factor[1], 6),
            "scale_z": round(self.scale_factor[2], 6),
            "bias_unit": "m/s^2",
        }

    def apply_calibration(self, raw: np.ndarray) -> np.ndarray:
        """Apply calibration correction to raw measurement."""
        corrected = (raw - self.bias) / self.scale_factor
        return corrected

    def compute_error_budget(self, temp_range: tuple = (-40, 85)) -> dict:
        """
        Compute sensor error budget including temperature effects.
        """
        bias_stability = np.sqrt(np.sum(self.bias**2))
        scale_error = np.max(np.abs(self.scale_factor - 1.0)) * 100

        # Temperature coefficient estimates (typical MEMS)
        tco_bias = 0.001 * (temp_range[1] - temp_range[0])  # mg/C typical
        tco_scale = 0.01 * (temp_range[1] - temp_range[0])  # ppm/C typical

        return {
            "bias_offset_mg": round(bias_stability / self.GRAVITY * 1000, 3),
            "scale_factor_error_pct": round(scale_error, 4),
            "temp_bias_drift_mg": round(tco_bias, 3),
            "temp_scale_drift_ppm": round(tco_scale, 1),
            "temp_range_c": f"{temp_range[0]} to {temp_range[1]}",
            "rss_total_error_mg": round(
                np.sqrt((bias_stability/self.GRAVITY*1000)**2 + tco_bias**2), 3
            )
        }

    def plot_calibration_results(self, save_path: str = None):
        """Plot calibration results with before/after comparison."""
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        positions = ['+x', '-x', '+y', '-y', '+z', '-z']
        g = self.GRAVITY

        # Expected values
        expected = {
            '+x': [g, 0, 0], '-x': [-g, 0, 0],
            '+y': [0, g, 0], '-y': [0, -g, 0],
            '+z': [0, 0, g], '-z': [0, 0, -g],
        }

        # Before calibration
        ax1 = axes[0]
        errors_before = []
        for pos in positions:
            raw = self.raw_data[pos]
            exp = np.array(expected[pos])
            err = np.linalg.norm(raw - exp)
            errors_before.append(err)
        ax1.bar(positions, errors_before, color='#E74C3C', alpha=0.7)
        ax1.set_ylabel('Error Magnitude (m/s^2)')
        ax1.set_title('Before Calibration')
        ax1.grid(True, alpha=0.3, axis='y')

        # After calibration
        ax2 = axes[1]
        errors_after = []
        for pos in positions:
            raw = self.raw_data[pos]
            corrected = self.apply_calibration(raw)
            exp = np.array(expected[pos])
            err = np.linalg.norm(corrected - exp)
            errors_after.append(err)
        ax2.bar(positions, errors_after, color='#27AE60', alpha=0.7)
        ax2.set_ylabel('Error Magnitude (m/s^2)')
        ax2.set_title('After Calibration')
        ax2.grid(True, alpha=0.3, axis='y')

        plt.suptitle('MEMS Accelerometer 6-Position Calibration', fontweight='bold')
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.show()


if __name__ == "__main__":
    print("=== MEMS IMU Calibration Demo ===\n")

    cal = MEMSCalibrator(sensor_type="accelerometer")
    cal.generate_test_data(
        bias=np.array([0.05, -0.03, 0.08]),
        scale_error=np.array([0.002, -0.001, 0.003]),
        noise_rms=0.005
    )

    results = cal.calibrate_six_position()
    print("Calibration Results:")
    for k, v in results.items():
        print(f"  {k}: {v}")

    errors = cal.compute_error_budget(temp_range=(-40, 125))
    print("\nError Budget:")
    for k, v in errors.items():
        print(f"  {k}: {v}")

    cal.plot_calibration_results()
