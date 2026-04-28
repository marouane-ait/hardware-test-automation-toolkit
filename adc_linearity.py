"""
ADC Linearity Characterization Module
======================================
Tools for measuring and correcting ADC non-linearity including
DNL, INL, and gain/offset errors.

Applications:
- Mixed-signal IC characterization
- ADC/DAC testing and validation
- ASIC validation pipelines
- Data converter error budget analysis
"""

import numpy as np
from scipy.interpolate import interp1d
import matplotlib.pyplot as plt


class ADCLinearityAnalyzer:
    """Characterize and correct ADC linearity errors."""

    def __init__(self, resolution_bits: int = 12, vref: float = 3.3):
        """
        Args:
            resolution_bits: ADC resolution (e.g., 12 for 12-bit ADC)
            vref: Reference voltage in volts
        """
        self.bits = resolution_bits
        self.n_codes = 2 ** resolution_bits
        self.vref = vref
        self.lsb = vref / self.n_codes
        self.histogram = None
        self.transfer_function = None

    def load_histogram(self, histogram: np.ndarray):
        """Load code histogram from ramp or sine test."""
        self.histogram = np.asarray(histogram, dtype=np.float64)

    def generate_ramp_test(self, n_samples: int = 1000000,
                            gain_error: float = 0.002,
                            offset_error: float = 0.001,
                            inl_amplitude: float = 0.5):
        """
        Simulate a ramp test with realistic ADC non-linearity.

        Args:
            n_samples: Total number of samples in the ramp
            gain_error: Fractional gain error
            offset_error: Offset error in LSB
            inl_amplitude: Peak INL distortion in LSB
        """
        # Ideal ramp input
        v_input = np.linspace(0, self.vref, n_samples)

        # Apply gain and offset errors
        v_measured = v_input * (1 + gain_error) + offset_error * self.lsb

        # Add sinusoidal INL distortion (models typical DAC/ADC behavior)
        codes_ideal = v_measured / self.lsb
        inl_distortion = inl_amplitude * np.sin(
            np.pi * codes_ideal / self.n_codes
        )
        codes_actual = np.clip(
            np.round(codes_ideal + inl_distortion).astype(int),
            0, self.n_codes - 1
        )

        # Build histogram
        self.histogram = np.bincount(codes_actual, minlength=self.n_codes).astype(float)

        # Store transfer function
        self.transfer_function = {
            "input_voltage": v_input,
            "output_codes": codes_actual
        }

    def compute_dnl(self) -> np.ndarray:
        """
        Compute Differential Non-Linearity (DNL) from histogram.

        DNL[k] = (actual_width[k] / ideal_width) - 1

        Returns:
            DNL array in LSB units
        """
        if self.histogram is None:
            raise ValueError("No histogram data. Call load_histogram() or generate_ramp_test().")

        # Exclude first and last codes (clipping bins)
        h = self.histogram[1:-1]
        ideal_count = np.mean(h)
        dnl = (h / ideal_count) - 1.0

        return dnl

    def compute_inl(self, method: str = "endpoint") -> np.ndarray:
        """
        Compute Integral Non-Linearity (INL).

        Args:
            method: "endpoint" for endpoint fit, "bestfit" for least-squares

        Returns:
            INL array in LSB units
        """
        dnl = self.compute_dnl()
        inl = np.cumsum(dnl)

        if method == "endpoint":
            # Remove endpoint-fitted line
            x = np.arange(len(inl))
            slope = (inl[-1] - inl[0]) / (len(inl) - 1)
            inl = inl - (slope * x + inl[0])
        elif method == "bestfit":
            x = np.arange(len(inl))
            coeffs = np.polyfit(x, inl, 1)
            inl = inl - np.polyval(coeffs, x)

        return inl

    def compute_errors(self) -> dict:
        """Compute comprehensive ADC error metrics."""
        dnl = self.compute_dnl()
        inl = self.compute_inl()

        return {
            "dnl_max_lsb": round(float(np.max(dnl)), 4),
            "dnl_min_lsb": round(float(np.min(dnl)), 4),
            "dnl_rms_lsb": round(float(np.sqrt(np.mean(dnl**2))), 4),
            "inl_max_lsb": round(float(np.max(inl)), 4),
            "inl_min_lsb": round(float(np.min(inl)), 4),
            "inl_rms_lsb": round(float(np.sqrt(np.mean(inl**2))), 4),
            "missing_codes": int(np.sum(self.histogram[1:-1] == 0)),
            "enob_estimate": round(self.bits - np.log2(1 + np.max(np.abs(inl))), 2)
        }

    def generate_calibration_lut(self, inl: np.ndarray = None) -> np.ndarray:
        """
        Generate a calibration look-up table to correct INL errors.

        Returns:
            LUT mapping raw ADC codes to corrected codes
        """
        if inl is None:
            inl = self.compute_inl()

        codes = np.arange(1, len(inl) + 1)
        corrected = codes - inl
        lut = np.round(corrected).astype(int)
        lut = np.clip(lut, 0, self.n_codes - 1)

        # Add boundary codes
        full_lut = np.arange(self.n_codes)
        full_lut[1:len(lut)+1] = lut

        return full_lut

    def plot_dnl_inl(self, title: str = "ADC Linearity", save_path: str = None):
        """Plot DNL and INL on a dual-axis chart."""
        dnl = self.compute_dnl()
        inl = self.compute_inl()
        codes = np.arange(1, len(dnl) + 1)

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

        ax1.bar(codes, dnl, width=1.0, color='#2E86C1', alpha=0.7)
        ax1.axhline(y=0.5, color='r', linestyle='--', alpha=0.5, label='+0.5 LSB')
        ax1.axhline(y=-0.5, color='r', linestyle='--', alpha=0.5, label='-0.5 LSB')
        ax1.set_ylabel('DNL (LSB)')
        ax1.set_title(f'{title} - Differential Non-Linearity')
        ax1.legend(fontsize=8)
        ax1.grid(True, alpha=0.3)

        ax2.plot(codes, inl, linewidth=1.0, color='#E74C3C')
        ax2.axhline(y=0, color='gray', linestyle='-', alpha=0.3)
        ax2.set_ylabel('INL (LSB)')
        ax2.set_xlabel('Code')
        ax2.set_title(f'{title} - Integral Non-Linearity')
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.show()


if __name__ == "__main__":
    print("=== ADC Linearity Characterization Demo ===\n")

    analyzer = ADCLinearityAnalyzer(resolution_bits=10, vref=3.3)
    analyzer.generate_ramp_test(
        n_samples=500000,
        gain_error=0.001,
        offset_error=0.5,
        inl_amplitude=0.8
    )

    errors = analyzer.compute_errors()
    print("ADC Error Metrics:")
    for k, v in errors.items():
        print(f"  {k}: {v}")

    # Generate calibration LUT
    lut = analyzer.generate_calibration_lut()
    print(f"\nCalibration LUT size: {len(lut)} entries")

    analyzer.plot_dnl_inl("10-bit ADC Characterization")
