# Hardware Test Automation Toolkit

A Python-based toolkit for hardware test automation, signal processing, sensor calibration, and waveform analysis — designed for embedded systems validation and instrumentation engineering workflows.

## Overview

This toolkit provides reusable modules for electrical engineers working with analog/mixed-signal systems, sensor characterization, and hardware-software integration testing. Built with NumPy, SciPy, and Matplotlib for efficient data processing and visualization.

## Features

### Signal Processing (`signal_processing/`)
- **noise_analysis.py** — Noise modeling, SNR estimation, and spectral density analysis for analog circuits
- **impedance_analyzer.py** — Impedance characterization and Bode plot generation for RF and mixed-signal systems
- **adc_linearity.py** — ADC linearity correction, DNL/INL measurement, and calibration routines

### Sensor Calibration (`sensor_calibration/`)
- **temperature_calibration.py** — Multi-point temperature sensor calibration with error budget analysis across voltage and temperature corners
- **mems_imu_calibration.py** — MEMS IMU (accelerometer/gyroscope) calibration with bias estimation and cross-axis compensation

### Waveform Analysis (`waveform_analysis/`)
- **waveform_capture.py** — Time-series waveform data processing, peak detection, and frequency analysis from oscilloscope/DAQ captures
- **can_bus_decoder.py** — CAN bus message decoder and signal extraction for automotive ECU diagnostics

### Test Bench Automation (`test_bench/`)
- **instrument_interface.py** — SCPI command interface for oscilloscopes, signal generators, and spectrum analyzers
- **test_runner.py** — Automated test sequence runner with pass/fail criteria and engineering report generation

## Tech Stack

- **Python 3.10+**
- **NumPy** — Numerical computation and array operations
- **SciPy** — Signal processing, curve fitting, and optimization
- **Matplotlib** — Engineering plots, Bode diagrams, and waveform visualization
- **pandas** — Time-series data pipeline management

## Installation

```bash
git clone https://github.com/marouane-ait/hardware-test-automation-toolkit.git
cd hardware-test-automation-toolkit
pip install -r requirements.txt
```

## Usage Examples

### Noise Analysis
```python
from signal_processing.noise_analysis import NoiseAnalyzer

analyzer = NoiseAnalyzer(sampling_rate=1e6)
analyzer.load_waveform("data/adc_output.csv")
snr = analyzer.compute_snr()
analyzer.plot_spectral_density()
```

### Temperature Sensor Calibration
```python
from sensor_calibration.temperature_calibration import TempCalibrator

cal = TempCalibrator()
cal.add_reference_points(temps=[25, 50, 85, 125], voltages=[0.5, 1.1, 1.8, 2.6])
cal.fit_model(order=3)
cal.error_budget_analysis(voltage_corners=[3.0, 3.3, 3.6])
cal.generate_report("reports/temp_cal_report.pdf")
```

### CAN Bus Decoding
```python
from waveform_analysis.can_bus_decoder import CANDecoder

decoder = CANDecoder(dbc_file="vehicle.dbc")
decoder.load_trace("data/can_trace.blf")
signals = decoder.extract_signals(message_id=0x123)
decoder.plot_signal_timeline(signals)
```

## Project Structure

```
hardware-test-automation-toolkit/
├── signal_processing/
│   ├── noise_analysis.py
│   ├── impedance_analyzer.py
│   └── adc_linearity.py
├── sensor_calibration/
│   ├── temperature_calibration.py
│   └── mems_imu_calibration.py
├── waveform_analysis/
│   ├── waveform_capture.py
│   └── can_bus_decoder.py
├── test_bench/
│   ├── instrument_interface.py
│   └── test_runner.py
├── requirements.txt
└── README.md
```

## Applications

- Automotive EE system validation (ADAS, body/comfort, powertrain)
- ASIC/FPGA validation and mixed-signal IC characterization
- PCB-level hardware debugging and signal integrity analysis
- Sensor calibration for MEMS, temperature, and pressure sensors
- Power electronics testing and battery management system validation
- EMI/EMC pre-compliance measurement automation

## Standards Alignment

Designed with awareness of:
- **ISO 26262** — Functional Safety for automotive systems
- **ISO/SAE 21434** — Cybersecurity engineering for road vehicles

## License

MIT License

## Author

**Marouane Aitalla** — Hardware Systems Engineer  
[LinkedIn](https://linkedin.com/in/marouane-aitalla-260243180)
