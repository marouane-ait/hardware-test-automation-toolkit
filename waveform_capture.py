"""
Waveform Capture and Analysis Module
======================================
Time-series waveform processing for oscilloscope and DAQ data including
peak detection, frequency analysis, and rise/fall time measurement.
"""

import numpy as np
from scipy import signal as sp_signal
from scipy.fft import fft, fftfreq
import matplotlib.pyplot as plt


class WaveformAnalyzer:
    """Process and analyze time-series waveform data from hardware captures."""

    def __init__(self, sampling_rate: float):
        self.fs = sampling_rate
        self.data = None
        self.time = None

    def load_csv(self, filepath: str, time_col: int = 0, data_col: int = 1,
                  delimiter: str = ',', skip_header: int = 1):
        """Load waveform from CSV file (oscilloscope export format)."""
        raw = np.loadtxt(filepath, delimiter=delimiter, skiprows=skip_header)
        self.time = raw[:, time_col]
        self.data = raw[:, data_col]
        self.fs = 1.0 / np.mean(np.diff(self.time))

    def load_array(self, data: np.ndarray, time: np.ndarray = None):
        """Load waveform from numpy arrays."""
        self.data = np.asarray(data, dtype=np.float64)
        self.time = time if time is not None else np.arange(len(data)) / self.fs

    def generate_test_waveform(self, freq: float = 1e3, amplitude: float = 3.3,
                                 waveform_type: str = "square", duration: float = 0.01,
                                 rise_time: float = 1e-6):
        """Generate a synthetic test waveform."""
        n = int(duration * self.fs)
        self.time = np.arange(n) / self.fs

        if waveform_type == "sine":
            self.data = amplitude * np.sin(2 * np.pi * freq * self.time)
        elif waveform_type == "square":
            ideal = amplitude * sp_signal.square(2 * np.pi * freq * self.time)
            # Apply RC rise time filter
            tau = rise_time / 2.2
            alpha = 1.0 / (tau * self.fs + 1)
            self.data = sp_signal.lfilter([alpha], [1, alpha - 1], ideal)
        elif waveform_type == "sawtooth":
            self.data = amplitude * sp_signal.sawtooth(2 * np.pi * freq * self.time)

        # Add realistic noise
        self.data += np.random.normal(0, amplitude * 0.01, n)

    def measure_frequency(self) -> float:
        """Measure dominant frequency using FFT peak detection."""
        n = len(self.data)
        spectrum = np.abs(fft(self.data * np.hanning(n)))[:n // 2]
        freqs = fftfreq(n, 1 / self.fs)[:n // 2]
        peak_idx = np.argmax(spectrum[1:]) + 1
        return round(freqs[peak_idx], 2)

    def measure_rise_fall_time(self, low_pct: float = 10, high_pct: float = 90) -> dict:
        """Measure rise and fall times between percentage thresholds."""
        v_min, v_max = np.min(self.data), np.max(self.data)
        v_range = v_max - v_min
        v_low = v_min + v_range * low_pct / 100
        v_high = v_min + v_range * high_pct / 100

        # Find first rising edge
        rising = np.where(np.diff(self.data > (v_min + v_range / 2)) > 0)[0]
        if len(rising) == 0:
            return {"rise_time_s": None, "fall_time_s": None}

        edge_idx = rising[0]
        window = slice(max(0, edge_idx - 50), min(len(self.data), edge_idx + 200))
        edge_data = self.data[window]
        edge_time = self.time[window]

        # Rise time
        try:
            t_low = np.interp(v_low, edge_data[:100], edge_time[:100])
            t_high = np.interp(v_high, edge_data[:100], edge_time[:100])
            rise_time = abs(t_high - t_low)
        except Exception:
            rise_time = None

        # Find first falling edge
        falling = np.where(np.diff(self.data > (v_min + v_range / 2)) < 0)[0]
        fall_time = None
        if len(falling) > 0:
            f_idx = falling[0]
            f_window = slice(max(0, f_idx - 50), min(len(self.data), f_idx + 200))
            f_data = self.data[f_window]
            f_time = self.time[f_window]
            try:
                t_high_f = f_time[np.argmin(np.abs(f_data - v_high))]
                t_low_f = f_time[np.argmin(np.abs(f_data - v_low))]
                fall_time = abs(t_low_f - t_high_f)
            except Exception:
                pass

        return {
            "rise_time_s": rise_time,
            "fall_time_s": fall_time,
            "measurement_thresholds": f"{low_pct}%-{high_pct}%"
        }

    def measure_statistics(self) -> dict:
        """Compute standard waveform statistics."""
        return {
            "vpp": round(np.ptp(self.data), 6),
            "vrms": round(np.sqrt(np.mean(self.data**2)), 6),
            "vmax": round(np.max(self.data), 6),
            "vmin": round(np.min(self.data), 6),
            "vmean": round(np.mean(self.data), 6),
            "frequency_hz": self.measure_frequency(),
            "n_samples": len(self.data),
            "duration_s": round(self.time[-1] - self.time[0], 8)
        }

    def plot_waveform(self, title: str = "Waveform", save_path: str = None):
        """Plot time-domain waveform with measurements overlay."""
        stats = self.measure_statistics()

        fig, ax = plt.subplots(figsize=(12, 5))
        ax.plot(self.time * 1e6, self.data, linewidth=0.8, color='#2E86C1')
        ax.axhline(y=stats['vmean'], color='orange', linestyle='--', alpha=0.5,
                    label=f"Mean: {stats['vmean']:.3f} V")
        ax.set_xlabel('Time (us)')
        ax.set_ylabel('Voltage (V)')
        ax.set_title(f"{title} | Freq: {stats['frequency_hz']} Hz | Vpp: {stats['vpp']:.3f} V")
        ax.legend()
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.show()


if __name__ == "__main__":
    print("=== Waveform Analysis Demo ===\n")

    analyzer = WaveformAnalyzer(sampling_rate=100e6)
    analyzer.generate_test_waveform(freq=1e3, amplitude=3.3,
                                     waveform_type="square", rise_time=100e-9)

    stats = analyzer.measure_statistics()
    print("Waveform Statistics:")
    for k, v in stats.items():
        print(f"  {k}: {v}")

    timing = analyzer.measure_rise_fall_time()
    print("\nTiming Measurements:")
    for k, v in timing.items():
        print(f"  {k}: {v}")

    analyzer.plot_waveform("1 kHz Square Wave - Signal Integrity Test")
