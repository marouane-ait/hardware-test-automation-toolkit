"""
Instrument Interface Module
============================
SCPI command abstraction layer for controlling lab test equipment
including oscilloscopes, signal generators, spectrum analyzers, and DAQs.

Note: This module provides a simulation layer for development and testing.
For real hardware, replace SimulatedConnection with pyvisa or socket connections.
"""

import time
import numpy as np
from dataclasses import dataclass


@dataclass
class MeasurementResult:
    """Container for instrument measurement results."""
    value: float
    unit: str
    timestamp: float
    channel: str = ""
    instrument: str = ""


class SimulatedConnection:
    """Simulated instrument connection for testing without hardware."""

    def __init__(self, instrument_id: str):
        self.id = instrument_id
        self.connected = True

    def write(self, command: str):
        pass

    def query(self, command: str) -> str:
        if "*IDN?" in command:
            return f"Simulated,{self.id},SN001,v1.0"
        elif "MEAS:FREQ?" in command:
            return str(round(1000 + np.random.normal(0, 0.1), 4))
        elif "MEAS:VPP?" in command:
            return str(round(3.3 + np.random.normal(0, 0.01), 4))
        elif "MEAS:VRMS?" in command:
            return str(round(1.65 + np.random.normal(0, 0.005), 4))
        return "0.0"

    def close(self):
        self.connected = False


class SCPIInstrument:
    """Base SCPI instrument controller."""

    def __init__(self, address: str, name: str = "", simulated: bool = True):
        self.address = address
        self.name = name
        self.simulated = simulated
        self.conn = None

    def connect(self):
        """Establish connection to instrument."""
        if self.simulated:
            self.conn = SimulatedConnection(self.name)
        else:
            # For real hardware: import pyvisa; rm = pyvisa.ResourceManager()
            # self.conn = rm.open_resource(self.address)
            raise NotImplementedError("Real VISA connection requires pyvisa library")
        return self.identify()

    def disconnect(self):
        if self.conn:
            self.conn.close()

    def write(self, command: str):
        self.conn.write(command)

    def query(self, command: str) -> str:
        return self.conn.query(command)

    def identify(self) -> str:
        return self.query("*IDN?")

    def reset(self):
        self.write("*RST")
        self.write("*CLS")


class Oscilloscope(SCPIInstrument):
    """Oscilloscope controller with measurement and acquisition methods."""

    def __init__(self, address: str, **kwargs):
        super().__init__(address, name="Oscilloscope", **kwargs)

    def configure_channel(self, channel: int, scale_v: float,
                           coupling: str = "DC", impedance: str = "1M"):
        """Configure oscilloscope channel."""
        ch = f"CH{channel}"
        self.write(f"{ch}:SCALE {scale_v}")
        self.write(f"{ch}:COUPLING {coupling}")
        self.write(f"{ch}:IMPEDANCE {impedance}")

    def configure_timebase(self, scale_s: float, position: float = 0):
        """Configure horizontal timebase."""
        self.write(f"HORIZONTAL:SCALE {scale_s}")
        self.write(f"HORIZONTAL:POSITION {position}")

    def configure_trigger(self, channel: int, level_v: float,
                           edge: str = "RISING"):
        """Configure trigger settings."""
        self.write(f"TRIGGER:EDGE:SOURCE CH{channel}")
        self.write(f"TRIGGER:EDGE:LEVEL {level_v}")
        self.write(f"TRIGGER:EDGE:SLOPE {edge}")

    def measure_frequency(self, channel: int = 1) -> MeasurementResult:
        val = float(self.query(f"MEAS:FREQ? CH{channel}"))
        return MeasurementResult(val, "Hz", time.time(), f"CH{channel}", self.name)

    def measure_vpp(self, channel: int = 1) -> MeasurementResult:
        val = float(self.query(f"MEAS:VPP? CH{channel}"))
        return MeasurementResult(val, "V", time.time(), f"CH{channel}", self.name)

    def measure_vrms(self, channel: int = 1) -> MeasurementResult:
        val = float(self.query(f"MEAS:VRMS? CH{channel}"))
        return MeasurementResult(val, "V", time.time(), f"CH{channel}", self.name)


class SignalGenerator(SCPIInstrument):
    """Signal generator controller."""

    def __init__(self, address: str, **kwargs):
        super().__init__(address, name="SignalGenerator", **kwargs)

    def configure_output(self, frequency: float, amplitude: float,
                          waveform: str = "SIN", offset: float = 0):
        self.write(f"SOURCE:FUNCTION {waveform}")
        self.write(f"SOURCE:FREQUENCY {frequency}")
        self.write(f"SOURCE:VOLTAGE:AMPLITUDE {amplitude}")
        self.write(f"SOURCE:VOLTAGE:OFFSET {offset}")

    def enable_output(self, channel: int = 1):
        self.write(f"OUTPUT{channel} ON")

    def disable_output(self, channel: int = 1):
        self.write(f"OUTPUT{channel} OFF")


if __name__ == "__main__":
    print("=== Instrument Interface Demo ===\n")

    # Oscilloscope
    scope = Oscilloscope("TCPIP::192.168.1.100::INSTR", simulated=True)
    idn = scope.connect()
    print(f"Connected: {idn}")

    scope.configure_channel(1, scale_v=1.0, coupling="DC")
    scope.configure_timebase(scale_s=0.001)
    scope.configure_trigger(1, level_v=1.65)

    freq = scope.measure_frequency(1)
    vpp = scope.measure_vpp(1)
    print(f"Frequency: {freq.value} {freq.unit}")
    print(f"Vpp: {vpp.value} {vpp.unit}")
    scope.disconnect()

    # Signal Generator
    siggen = SignalGenerator("TCPIP::192.168.1.101::INSTR", simulated=True)
    siggen.connect()
    siggen.configure_output(frequency=1e3, amplitude=3.3, waveform="SIN")
    siggen.enable_output()
    print("\nSignal generator configured: 1 kHz, 3.3 Vpp sine wave")
    siggen.disconnect()
