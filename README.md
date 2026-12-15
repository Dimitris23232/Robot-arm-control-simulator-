# 3D Robot Arm Control Simulator

GIF_HERE![demo](docs/demo.gif)

A physics simulation of a 3-joint robot arm (base yaw, shoulder, elbow) in Python, built from scratch to compare three classic controllers: **PID**, **PD + gravity compensation** and **computed torque**. Move the target in 3D, switch controllers, add a hidden payload or kick the arm, and watch the tracking error and motor torques live.

## What's inside

- **Kinematics:** closed-form forward and inverse kinematics, verified with round-trip tests
- **Dynamics:** Lagrangian model `M(q)q̈ + C(q,q̇)q̇ + g(q) = τ`, integrated with RK4 at 1 kHz. Energy is conserved to within 2·10⁻⁷ % over 10 s
- **Control:** PID with anti-windup, PD + gravity compensation, and computed torque with optional feedforward, all with motor torque limits
- **Experiments:** headless scripts that produce every figure and number below
- **Tests:** 13 pytest tests covering kinematics, dynamics and controllers

## Results

**Step to a target, with and without an unknown 1 kg payload**

| Controller | Payload | Settling time (2 cm) | Final error |
|---|---|---|---|
| PID | 0 kg | 4.57 s | 15.5 mm |
| PD + gravity | 0 kg | 1.35 s | 0.0 mm |
| Computed torque | 0 kg | 1.44 s | 0.0 mm |
| PID | 1 kg | 3.84 s | 10.0 mm |
| PD + gravity | 1 kg | never | 123.9 mm |
| Computed torque | 1 kg | never | 221.2 mm |

STEP_PLOT_HERE![step response](docs/step_response.png)

**Tracking a tilted circle (0.63 m/s), RMS tip error**

| Controller | No feedforward | Feedforward | Feedforward + 1 kg payload |
|---|---|---|---|
| PID | 15.2 cm | 5.9 cm | 14.6 cm |
| PD + gravity | 13.2 cm | 3.2 cm | 14.0 cm |
| Computed torque | 23.2 cm | **0.0 cm** | 25.2 cm |

CIRCLE_PLOT_HERE![circle tracking](docs/circle_tracking.png)

### What I found

- **With a perfect model, computed torque + feedforward tracks exactly** (0.0 cm). Without feedforward it lags 23.2 cm, which matches the theoretical lag of (2ζ/ωₙ)·v ≈ 25 cm.
- **It is also the most fragile.** An unknown 1 kg payload makes it the worst controller in both experiments, because it trusts a model that is now wrong.
- **PID is the only one that still reaches a fixed target under an unknown payload**, because its integral term learns the extra load. It is slower and less precise otherwise.
- Trade-off: model-based control buys precision at the cost of robustness.

## Run it

```bash
git clone https://github.com/YOUR-USERNAME/Robot-arm-control-simulator-.git
cd Robot-arm-control-simulator-
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m armsim.app             # interactive simulator
python -m pytest                 # run the tests
python -m experiments.step_response
python -m experiments.circle_tracking
```

## Project layout

```
armsim/        kinematics, dynamics, controllers, simulator, interactive app
experiments/   scripts that generate the figures and results
tests/         pytest tests
docs/          figures, results table, demo GIF
```

## Limitations and next steps

- Links are modelled as point masses at their ends, not distributed bodies
- No motor dynamics, sensor noise or time delay
- Next: adaptive control to estimate the payload online, and a wrist for full 6-DOF orientation

## Built with

Python, numpy, matplotlib, pytest