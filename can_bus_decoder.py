"""
CAN Bus Message Decoder
========================
Decode and analyze CAN bus frames for automotive ECU diagnostics.
Supports signal extraction, DBC-style definitions, and timeline plotting.

Applications:
- Automotive ECU validation and diagnostics
- Vehicle network signal integrity analysis
- Hardware-software integration testing (CAN/LIN protocols)
"""

import numpy as np
from dataclasses import dataclass
import matplotlib.pyplot as plt


@dataclass
class CANSignal:
    """Definition of a signal within a CAN message."""
    name: str
    start_bit: int
    length: int
    scale: float = 1.0
    offset: float = 0.0
    unit: str = ""
    byte_order: str = "little_endian"
    signed: bool = False


@dataclass
class CANMessage:
    """Definition of a CAN message."""
    msg_id: int
    name: str
    dlc: int = 8
    signals: list = None

    def __post_init__(self):
        if self.signals is None:
            self.signals = []


class CANDecoder:
    """Decode CAN bus frames and extract physical signal values."""

    def __init__(self):
        self.messages = {}
        self.trace_data = []

    def add_message(self, message: CANMessage):
        """Register a CAN message definition."""
        self.messages[message.msg_id] = message

    def load_sample_database(self):
        """Load a sample automotive CAN database for demo purposes."""
        # Engine RPM and coolant temperature
        engine_msg = CANMessage(msg_id=0x100, name="EngineData", dlc=8)
        engine_msg.signals = [
            CANSignal("EngineRPM", start_bit=0, length=16, scale=0.25, unit="rpm"),
            CANSignal("CoolantTemp", start_bit=16, length=8, scale=1.0,
                       offset=-40, unit="C"),
            CANSignal("ThrottlePos", start_bit=24, length=8, scale=0.392, unit="%"),
        ]
        self.add_message(engine_msg)

        # Vehicle speed and odometer
        vehicle_msg = CANMessage(msg_id=0x200, name="VehicleSpeed", dlc=8)
        vehicle_msg.signals = [
            CANSignal("Speed", start_bit=0, length=16, scale=0.01, unit="km/h"),
            CANSignal("Odometer", start_bit=16, length=32, scale=0.1, unit="km"),
        ]
        self.add_message(vehicle_msg)

        # Battery / power electronics (BYD-style EV)
        bms_msg = CANMessage(msg_id=0x300, name="BatteryStatus", dlc=8)
        bms_msg.signals = [
            CANSignal("BatteryVoltage", start_bit=0, length=16, scale=0.1, unit="V"),
            CANSignal("BatteryCurrent", start_bit=16, length=16, scale=0.1,
                       offset=-1000, unit="A", signed=True),
            CANSignal("SOC", start_bit=32, length=8, scale=0.5, unit="%"),
            CANSignal("BatteryTemp", start_bit=40, length=8, scale=1.0,
                       offset=-40, unit="C"),
        ]
        self.add_message(bms_msg)

    def decode_signal(self, data_bytes: bytes, sig: CANSignal) -> float:
        """Extract and scale a physical signal from raw CAN data bytes."""
        # Convert bytes to integer (little endian)
        raw_int = int.from_bytes(data_bytes, byteorder='little')

        # Extract bits
        mask = (1 << sig.length) - 1
        raw_value = (raw_int >> sig.start_bit) & mask

        # Handle signed values
        if sig.signed and raw_value >= (1 << (sig.length - 1)):
            raw_value -= (1 << sig.length)

        # Apply scaling
        physical = raw_value * sig.scale + sig.offset
        return round(physical, 4)

    def generate_trace(self, duration_s: float = 10.0, bus_rate_hz: float = 100):
        """Generate synthetic CAN trace data for testing."""
        self.trace_data = []
        n_frames = int(duration_s * bus_rate_hz)

        for i in range(n_frames):
            timestamp = i / bus_rate_hz

            for msg_id, msg in self.messages.items():
                data = bytearray(msg.dlc)

                if msg_id == 0x100:  # Engine
                    rpm = int((3000 + 500 * np.sin(2 * np.pi * 0.1 * timestamp)) / 0.25)
                    data[0:2] = rpm.to_bytes(2, 'little')
                    data[2] = int(85 + 40)  # 85C coolant
                    data[3] = int(30 / 0.392)  # 30% throttle

                elif msg_id == 0x200:  # Vehicle
                    speed = int((60 + 20 * np.sin(2 * np.pi * 0.05 * timestamp)) / 0.01)
                    data[0:2] = speed.to_bytes(2, 'little')

                elif msg_id == 0x300:  # Battery
                    voltage = int(380 / 0.1)
                    data[0:2] = voltage.to_bytes(2, 'little')
                    current = int((50 + 1000) / 0.1)
                    data[2:4] = current.to_bytes(2, 'little')
                    data[4] = int(75 / 0.5)  # 75% SOC
                    data[5] = int(30 + 40)  # 30C battery

                self.trace_data.append({
                    'timestamp': timestamp,
                    'msg_id': msg_id,
                    'data': bytes(data)
                })

    def extract_signals(self, msg_id: int) -> dict:
        """Extract all signals from a specific message across the trace."""
        if msg_id not in self.messages:
            raise ValueError(f"Unknown message ID: 0x{msg_id:X}")

        msg = self.messages[msg_id]
        result = {'timestamp': []}
        for sig in msg.signals:
            result[sig.name] = []

        for frame in self.trace_data:
            if frame['msg_id'] == msg_id:
                result['timestamp'].append(frame['timestamp'])
                for sig in msg.signals:
                    val = self.decode_signal(frame['data'], sig)
                    result[sig.name].append(val)

        return {k: np.array(v) for k, v in result.items()}

    def plot_signals(self, msg_id: int, title: str = None, save_path: str = None):
        """Plot all signals from a CAN message over time."""
        signals = self.extract_signals(msg_id)
        msg = self.messages[msg_id]
        time = signals['timestamp']

        n_signals = len(msg.signals)
        fig, axes = plt.subplots(n_signals, 1, figsize=(12, 3 * n_signals), sharex=True)
        if n_signals == 1:
            axes = [axes]

        for i, sig in enumerate(msg.signals):
            axes[i].plot(time, signals[sig.name], linewidth=1.0, color='#2E86C1')
            axes[i].set_ylabel(f"{sig.name} ({sig.unit})")
            axes[i].grid(True, alpha=0.3)

        axes[-1].set_xlabel('Time (s)')
        fig_title = title or f"CAN 0x{msg_id:03X} - {msg.name}"
        plt.suptitle(fig_title, fontweight='bold')
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.show()


if __name__ == "__main__":
    print("=== CAN Bus Decoder Demo ===\n")

    decoder = CANDecoder()
    decoder.load_sample_database()
    decoder.generate_trace(duration_s=10.0)

    # Decode engine data
    engine = decoder.extract_signals(0x100)
    print("Engine Data (first 5 samples):")
    for key in ['EngineRPM', 'CoolantTemp', 'ThrottlePos']:
        print(f"  {key}: {engine[key][:5]}")

    # Decode battery data
    battery = decoder.extract_signals(0x300)
    print("\nBattery Data (first 5 samples):")
    for key in ['BatteryVoltage', 'BatteryCurrent', 'SOC', 'BatteryTemp']:
        print(f"  {key}: {battery[key][:5]}")

    decoder.plot_signals(0x100, "Engine ECU - CAN Bus Diagnostics")
    decoder.plot_signals(0x300, "BMS - Battery Management System Telemetry")
