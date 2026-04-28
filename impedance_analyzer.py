"""
Impedance Characterization Module
==================================
Tools for impedance measurement analysis, Bode plot generation,
and equivalent circuit parameter extraction.

Designed for:
- RF front-end characterization
- Mixed-signal circuit impedance profiling
- Power electronics filter validation
- PCB trace impedance analysis
"""

import numpy as np
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt


class ImpedanceAnalyzer:
    """Analyze impedance measurements and generate Bode plots."""

    def __init__(self):
        self.frequencies = None
        self.impedance_mag = None
        self.impedance_phase = None
        self.z_complex = None

    def load_measurement(self, frequencies: np.ndarray,
                          magnitude: np.ndarray, phase_deg: np.ndarray):
        """
        Load impedance measurement data from VNA or impedance analyzer.

        Args:
            frequencies: Frequency sweep points in Hz
            magnitude: Impedance magnitude in Ohms
            phase_deg: Impedance phase in degrees
        """
        self.frequencies = np.asarray(frequencies)
        self.impedance_mag = np.asarray(magnitude)
        self.impedance_phase = np.asarray(phase_deg)
        phase_rad = np.radians(self.impedance_phase)
        self.z_complex = self.impedance_mag * np.exp(1j * phase_rad)

    def generate_rlc_model(self, r: float, l: float, c: float,
                            freq_range: tuple = (100, 1e8), n_points: int = 500):
        """
        Generate synthetic RLC series circuit impedance for model validation.

        Args:
            r: Resistance in Ohms
            l: Inductance in Henrys
            c: Capacitance in Farads
            freq_range: (start_freq, stop_freq) in Hz
            n_points: Number of frequency points
        """
        self.frequencies = np.logspace(
            np.log10(freq_range[0]), np.log10(freq_range[1]), n_points
        )
        omega = 2 * np.pi * self.frequencies
        z_r = r
        z_l = 1j * omega * l
        z_c = 1 / (1j * omega * c)
        self.z_complex = z_r + z_l + z_c
        self.impedance_mag = np.abs(self.z_complex)
        self.impedance_phase = np.degrees(np.angle(self.z_complex))

    def find_resonance(self) -> dict:
        """
        Find resonant frequency where impedance magnitude is minimum (series)
        or maximum (parallel).
        """
        min_idx = np.argmin(self.impedance_mag)
        max_idx = np.argmax(self.impedance_mag)

        return {
            "series_resonance_hz": self.frequencies[min_idx],
            "series_impedance_ohm": self.impedance_mag[min_idx],
            "parallel_resonance_hz": self.frequencies[max_idx],
            "parallel_impedance_ohm": self.impedance_mag[max_idx],
        }

    def extract_rlc_parameters(self) -> dict:
        """
        Extract equivalent RLC parameters from impedance data using
        curve fitting. Physical intuition-driven approach.
        """
        def rlc_series_mag(f, r, l, c):
            omega = 2 * np.pi * f
            z = np.sqrt(r**2 + (omega * l - 1 / (omega * c))**2)
            return z

        try:
            # Initial guess from resonance point
            res = self.find_resonance()
            f0 = res["series_resonance_hz"]
            r0 = res["series_impedance_ohm"]
            l0 = 1e-6  # 1 uH initial guess
            c0 = 1 / ((2 * np.pi * f0)**2 * l0)

            popt, pcov = curve_fit(
                rlc_series_mag, self.frequencies, self.impedance_mag,
                p0=[r0, l0, c0], maxfev=10000
            )
            perr = np.sqrt(np.diag(pcov))

            return {
                "R_ohm": round(popt[0], 4),
                "L_henry": popt[1],
                "C_farad": popt[2],
                "R_uncertainty": round(perr[0], 4),
                "L_uncertainty": perr[1],
                "C_uncertainty": perr[2],
                "resonant_freq_hz": round(1 / (2 * np.pi * np.sqrt(popt[1] * popt[2])), 2)
            }
        except Exception as e:
            return {"error": str(e)}

    def compute_q_factor(self) -> float:
        """Compute quality factor at resonance."""
        res = self.find_resonance()
        f0 = res["series_resonance_hz"]
        z_min = res["series_impedance_ohm"]

        # Find -3dB bandwidth
        z_3db = z_min * np.sqrt(2)
        above_3db = self.impedance_mag <= z_3db
        if np.sum(above_3db) < 2:
            return 0.0

        bw_freqs = self.frequencies[above_3db]
        bandwidth = bw_freqs[-1] - bw_freqs[0]

        q = f0 / bandwidth if bandwidth > 0 else float('inf')
        return round(q, 2)

    def plot_bode(self, title: str = "Impedance Bode Plot", save_path: str = None):
        """Generate standard Bode plot (magnitude and phase)."""
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

        # Magnitude
        ax1.semilogx(self.frequencies, 20 * np.log10(self.impedance_mag),
                      linewidth=1.5, color='#2E86C1')
        ax1.set_ylabel('Magnitude (dB Ohm)')
        ax1.set_title(title)
        ax1.grid(True, which='both', alpha=0.3)

        # Phase
        ax2.semilogx(self.frequencies, self.impedance_phase,
                      linewidth=1.5, color='#E74C3C')
        ax2.set_ylabel('Phase (degrees)')
        ax2.set_xlabel('Frequency (Hz)')
        ax2.set_ylim(-100, 100)
        ax2.grid(True, which='both', alpha=0.3)

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.show()

    def plot_nyquist(self, title: str = "Nyquist Plot", save_path: str = None):
        """Generate Nyquist plot (real vs imaginary impedance)."""
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.plot(self.z_complex.real, -self.z_complex.imag,
                linewidth=1.5, color='#2E86C1')
        ax.set_xlabel('Re(Z) [Ohm]')
        ax.set_ylabel('-Im(Z) [Ohm]')
        ax.set_title(title)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.show()


if __name__ == "__main__":
    print("=== Impedance Characterization Demo ===\n")

    analyzer = ImpedanceAnalyzer()

    # Model a series RLC: 10 Ohm, 1 uH, 100 nF
    analyzer.generate_rlc_model(r=10, l=1e-6, c=100e-9)

    # Find resonance
    res = analyzer.find_resonance()
    print("Resonance Analysis:")
    for k, v in res.items():
        print(f"  {k}: {v:.2f}")

    # Extract parameters
    params = analyzer.extract_rlc_parameters()
    print("\nExtracted RLC Parameters:")
    for k, v in params.items():
        print(f"  {k}: {v}")

    # Q factor
    q = analyzer.compute_q_factor()
    print(f"\nQ Factor: {q}")

    # Plots
    analyzer.plot_bode("Series RLC: 10 Ohm, 1 uH, 100 nF")
    analyzer.plot_nyquist("Nyquist - Series RLC Circuit")
