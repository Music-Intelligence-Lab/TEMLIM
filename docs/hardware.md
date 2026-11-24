# Sensor gloves

The instrument reads two sensor gloves. Each glove carries, on the forearm, an M5StickC Plus with its built-in
MPU6886 six-axis IMU, and five flex sensors and five force-sensitive resistors on the fingers. The method itself
only needs the 16 channels per hand listed below; any body or finger sensors that deliver them can replace the
gloves.

| Channels per hand | Unit on the host |
|---|---|
| specific force `ax ay az` | m/s² |
| angular rate `gx gy gz` | rad/s |
| flexion `flex0..4` | [0, 1], normalized by per-finger calibration endpoints |
| fingertip pressure `fsr0..4` | [0, 1], normalized by per-finger calibration endpoints |

## Firmware

The gloves run the firmware in its LIVE3 streaming mode (firmware is available on request). This repository contains only the host
side, which needs nothing else from the glove software:

- `motion_tokens/live/protocol.py`: LIVE3 packet codec (samples, status and info packets with CRC16), unit
  conversion and clock alignment;
- `motion_tokens/live/ble.py`: BLE client for both gloves (`bleak`), advertised as `Gluvn_L` and `Gluvn_R`, with
  reconnection, gap detection and resend requests, and the gyroscope calibration command sent before a take.

The firmware is an external dependency and is not part of this repository.

## Link check

```powershell
python -m motion_tokens ble-test --seconds 60
```

prints, every 2 s and per glove, connection state, samples, gaps, resends, reconnects, transport latency and the
firmware status (battery, queue, MTU), and writes a JSON report to `results/paper/ble_tests/`.
