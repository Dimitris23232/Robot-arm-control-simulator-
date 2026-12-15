| Controller | Payload (kg) | Settling time (2 cm) | Final error | RMS error |
|---|---|---|---|---|
| PID | 0 | 4.57 s | 15.5 mm | 64.4 cm |
| PD + gravity | 0 | 1.35 s | 0.0 mm | 62.9 cm |
| Computed torque | 0 | 1.44 s | 0.0 mm | 65.7 cm |
| PID | 1 | 3.84 s | 10.0 mm | 77.2 cm |
| PD + gravity | 1 | never | 123.9 mm | 74.8 cm |
| Computed torque | 1 | never | 221.2 mm | 79.9 cm |

### Circle tracking (4 s per lap)

| Controller | Payload (kg) | RMS error | Max error |
|---|---|---|---|
| PID | 0 | 15.4 cm | 18.7 cm |
| PD + gravity | 0 | 13.4 cm | 14.6 cm |
| Computed torque | 0 | 23.5 cm | 23.8 cm |
| PID | 1 | 21.8 cm | 28.9 cm |
| PD + gravity | 1 | 20.2 cm | 27.6 cm |
| Computed torque | 1 | 37.6 cm | 54.9 cm |

### Circle tracking with and without feedforward (4 s per lap)

| Controller | Payload (kg) | Feedforward | RMS error | Max error |
|---|---|---|---|---|
| PID | 0 | no | 15.2 cm | 18.4 cm |
| PD + gravity | 0 | no | 13.2 cm | 14.3 cm |
| Computed torque | 0 | no | 23.2 cm | 23.5 cm |
| PID | 1 | no | 21.6 cm | 28.7 cm |
| PD + gravity | 1 | no | 20.0 cm | 27.3 cm |
| Computed torque | 1 | no | 37.4 cm | 54.6 cm |
| PID | 0 | yes | 5.9 cm | 8.0 cm |
| PD + gravity | 0 | yes | 3.2 cm | 4.6 cm |
| Computed torque | 0 | yes | 0.0 cm | 0.0 cm |
| PID | 1 | yes | 14.6 cm | 20.2 cm |
| PD + gravity | 1 | yes | 14.0 cm | 19.7 cm |
| Computed torque | 1 | yes | 25.2 cm | 34.5 cm |
