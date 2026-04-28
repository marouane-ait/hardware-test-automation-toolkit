"""
Noise Analysis Module
=====================
Provides noise modeling, SNR estimation, and power spectral density analysis
for analog/mixed-signal circuit characterization.

Typical use cases:
- ADC output noise floor measurement
- Amplifier noise figure estimation
- Signal-to-noise ratio computation for sensor readout chains
"""

import numpy as np
from scipy import signal
from scipy.fft import fft, fftfreq
import matplotlib.pyplot as plt


class NoiseAnalyzer:
    """Analyze noise characteristics of analog/mixed-signal waveforms."""

    def __init__(self, sampling_rate: float, resolution_bits: int = 12):
        """
        Initialize NoiseAnalyzer.

        Args:
            sampling_rate: Sampling frequency in Hz (e.g., 1e6 for 1 MHz)
            resolution_bits: ADC resolution in bits (for quantization noise floor)
        """
        self.fs = sampling_rate
        self.resolution = resolution_bits
        self.data = None
        self.time = None

    def load_waveform(self, data: np.ndarray, time: np.ndarray = None):
        """Load waveform data from oscilloscope or DAQ capture."""
        self.data = np.asarray(data, dtype=np.float64)
        if time is not None:
            self.time = np.asarray(time, dtype=np.float64)
        else:
            self.time = np.arange(len(self.data)) / self.fs

    def generate_test_signal(self, frequency: float, amplitude: float,
                              noise_rms: float, duration: float = 0.01):
        """
        Generate a synthetic test signal with additive white Gaussian noise.
        Useful for validating analysis pipelines before connecting real hardware.

        Args:
            frequency: Signal frequency in Hz
            amplitude: Signal amplitude in volts
            noise_rms: RMS noise level in volts
            duration: Signal duration in seconds
        """
        n_samples = int(duration * self.fs)
        self.time = np.arange(n_samples) / self.fs
        clean_signal = amplitude * np.sin(2 * np.pi * frequency * self.time)
        noise = np.random.normal(0, noise_rms, n_samples)
        self.data = clean_signal + noise

    def compute_snr(self, signal_freq: float = None, bandwidth: float = None) -> dict:
        """
        Compute Signal-to-Noise Ratio using FFT-based spectral analysis.

        Args:
            signal_freq: Expected signal frequency (auto-detected if None)
            bandwidth: Measurement bandwidth in Hz (full bandwidth if None)

        Returns:
            Dictionary with SNR in dB, signal power, noise power, and ENOB
        """
        if self.data is None:
            raise ValueError("No waveform data loaded. Call load_waveform() first.")

        n = len(self.data)
        window = np.hanning(n)
        windowed = self.data * window

        # FFT computation
        spectrum = fft(windowed)
        freqs = fftfreq(n, 1 / self.fs)

        # Single-sided magnitude spectrum
        magnitude = 2.0 / n * np.abs(spectrum[:n // 2])
        pos_freqs = freqs[:n // 2]

        # Find signal peak
        if signal_freq is None:
            peak_idx = np.argmax(magnitude[1:]) + 1  # skip DC
            signal_freq = pos_freqs[peak_idx]
        else:
            peak_idx = np.argmin(np.abs(pos_freqs - signal_freq))

        # Signal power (peak +/- 5 bins)
        signal_bins = slice(max(1, peak_idx - 5), min(n // 2, peak_idx + 6))
        signal_power = np.sum(magnitude[signal_bins] ** 2)

        # Noise power (everything else, excluding DC)
        noise_magnitude = magnitude.copy()
        noise_magnitude[signal_bins] = 0
        noise_magnitude[0] = 0  # exclude DC

        if bandwidth:
            bw_bins = int(bandwidth / (self.fs / n))
            noise_magnitude[bw_bins:] = 0

        noise_power = np.sum(noise_magnitude ** 2)

        # SNR and ENOB calculation
        snr_db = 10 * np.log10(signal_power / noise_power) if noise_power > 0 else float('inf')
        enob = (snr_db - 1.76) / 6.02  # Effective Number of Bits

        # Theoretical quantization noise floor
        quant_snr = 6.02 * self.resolution + 1.76

        return {
            "snr_db": round(snr_db, 2),
            "signal_freq_hz": round(signal_freq, 2),
            "signal_power_dbfs": round(10 * np.log10(signal_power), 2),
            "noise_power_dbfs": round(10 * np.log10(noise_power), 2),
            "enob": round(enob, 2),
            "theoretical_snr_db": round(quant_snr, 2),
            "rms_noise_v": round(np.sqrt(noise_power), 6)
        }

    def compute_psd(self, nperseg: int = 1024) -> tuple:
        """
        Compute Power Spectral Density using Welch's method.

        Args:
            nperseg: Segment length for Welch estimation

        Returns:
            Tuple of (frequencies, PSD values in dB/Hz)
        """
        freqs, psd = signal.welch(self.data, fs=self.fs, nperseg=nperseg,
                                   window='hann', scaling='density')
        psd_db = 10 * np.log10(psd + 1e-20)  # avoid log(0)
        return freqs, psd_db

    def compute_noise_floor(self, percentile: float = 10) -> float:
        """
        Estimate noise floor from PSD using percentile method.
        Lower percentile = more conservative estimate.
        """
        freqs, psd_db = self.compute_psd()
        noise_floor = np.percentile(psd_db, percentile)
        return round(noise_floor, 2)

    def plot_spectral_density(self, title: str = "Power Spectral Density",
                               save_path: str = None):
        """Generate PSD plot with noise floor annotation."""
        freqs, psd_db = self.compute_psd()
        noise_floor = self.compute_noise_floor()

        fig, ax = plt.subplots(figsize=(10, 6))
        ax.semilogx(freqs[1:], psd_db[1:], linewidth=0.8, color='#2E86C1')
        ax.axhline(y=noise_floor, color='r', linestyle='--', alpha=0.7,
                    label=f'Noise Floor: {noise_floor:.1f} dB/Hz')
        ax.set_xlabel('Frequency (Hz)')
        ax.set_ylabel('Power Spectral Density (dB/Hz)')
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.show()

    def plot_time_domain(self, title: str = "Waveform Capture"):
        """Plot raw time-domain waveform."""
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(self.time * 1000, self.data, linewidth=0.5, color='#1A5276')
        ax.set_xlabel('Time (ms)')
        ax.set_ylabel('Amplitude (V)')
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()


# --- Demo / Self-test ---
if __name__ == "__main__":
    print("=== Noise Analysis Demo ===\n")

    # Simulate a 10 kHz sine wave sampled at 1 MHz with noise
    analyzer = NoiseAnalyzer(sampling_rate=1e6, resolution_bits=12)
    analyzer.generate_test_signal(
        frequency=10e3,
        amplitude=1.0,
        noise_rms=0.01,
        duration=0.01
    )

    # Compute SNR
    results = analyzer.compute_snr()
    print("SNR Analysis Results:")
    for key, value in results.items():
        print(f"  {key}: {value}")

    # Compute noise floor
    nf = analyzer.compute_noise_floor()
    print(f"\nEstimated Noise Floor: {nf} dB/Hz")

    # Generate plots
    analyzer.plot_time_domain("10 kHz Test Signal with Noise")
    analyzer.plot_spectral_density("PSD - 10 kHz Signal @ 1 MSPS")
