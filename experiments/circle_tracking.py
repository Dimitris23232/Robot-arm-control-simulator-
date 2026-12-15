import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from armsim.sim import Sim
from armsim.kinematics import forward_kinematics, inverse_kinematics
from armsim.dynamics import H, L1, L2
from armsim.controllers import PID, PDGravity, ComputedTorque

DT = 0.001
T_END = 12.0          # 3 laps
T_MEASURE = 4.0       # skip the first lap, measure laps 2 and 3
PERIOD = 4.0          # seconds per lap
CENTER = np.array([1.0, 0.0, 1.0])
RADIUS = 0.4
TILT = np.radians(30)
U = np.array([0.0, 1.0, 0.0])                          # circle axis 1 (sideways)
V = np.array([-np.sin(TILT), 0.0, np.cos(TILT)])       # circle axis 2 (tilted up)
CONTROLLERS = {"PID": PID, "PD + gravity": PDGravity, "Computed torque": ComputedTorque}


def circle(t):
    phi = 2 * np.pi * t / PERIOD
    return CENTER + RADIUS * (np.cos(phi) * U + np.sin(phi) * V)


def tip_of(q):
    return forward_kinematics(*q, h=H, l1=L1, l2=L2)[2]


def run(controller_class, payload):
    sim = Sim(controller_class())
    sim.payload = payload
    sim.q = np.array(inverse_kinematics(*circle(0)))    # start on the circle, at rest
    tips, errors = [], []
    for i in range(int(T_END / DT)):
        if i % 10 == 0:                                  # move the target every 10 ms
            sim.set_target(*circle(sim.t))
        sim.step(DT)
        if i % 10 == 0 and sim.t >= T_MEASURE:
            tip = tip_of(sim.q)
            tips.append(tip)
            errors.append(np.linalg.norm(tip - circle(sim.t)))
    return np.array(tips), np.array(errors)


fig = plt.figure(figsize=(12, 5))
rows = []
for k, payload in enumerate([0.0, 1.0]):
    ax = fig.add_subplot(1, 2, k + 1, projection="3d")
    ref = np.array([circle(t) for t in np.linspace(0, PERIOD, 200)])
    ax.plot(ref[:, 0], ref[:, 1], ref[:, 2], "k--", label="target")
    for name, cls in CONTROLLERS.items():
        tips, e = run(cls, payload)
        ax.plot(tips[:, 0], tips[:, 1], tips[:, 2], label=name)
        rows.append((name, payload, np.sqrt(np.mean(e**2)) * 100, e.max() * 100))
    ax.set_title(f"Payload {payload:.0f} kg")
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
ax.legend()
fig.tight_layout()
fig.savefig("docs/circle_tracking.png", dpi=150)

with open("docs/results.md", "a") as f:                  # "a" = add to the end
    f.write("\n### Circle tracking (4 s per lap)\n\n")
    f.write("| Controller | Payload (kg) | RMS error | Max error |\n|---|---|---|---|\n")
    for r in rows:
        f.write(f"| {r[0]} | {r[1]:.0f} | {r[2]:.1f} cm | {r[3]:.1f} cm |\n")

for r in rows:
    print(f"{r[0]:16s} payload {r[1]:.0f} kg   RMS {r[2]:5.1f} cm   max {r[3]:5.1f} cm")