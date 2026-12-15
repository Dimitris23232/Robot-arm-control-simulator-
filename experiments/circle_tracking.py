import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from armsim.sim import Sim
from armsim.kinematics import forward_kinematics, inverse_kinematics
from armsim.dynamics import H, L1, L2
from armsim.controllers import PID, PDGravity, ComputedTorque

DT = 0.001
T_END = 12.0
T_MEASURE = 4.0
PERIOD = 4.0
CENTER = np.array([1.0, 0.0, 1.0])
RADIUS = 0.4
TILT = np.radians(30)
U = np.array([0.0, 1.0, 0.0])
V = np.array([-np.sin(TILT), 0.0, np.cos(TILT)])
CONTROLLERS = {"PID": PID, "PD + gravity": PDGravity, "Computed torque": ComputedTorque}


def circle(t):
    phi = 2 * np.pi * t / PERIOD
    return CENTER + RADIUS * (np.cos(phi) * U + np.sin(phi) * V)


def joint_reference(t, h=1e-3):
    # Joint angles, speeds and accelerations along the circle (finite differences)
    q_prev = np.array(inverse_kinematics(*circle(t - h)))
    q_now = np.array(inverse_kinematics(*circle(t)))
    q_next = np.array(inverse_kinematics(*circle(t + h)))
    qd = (q_next - q_prev) / (2 * h)
    qdd = (q_next - 2 * q_now + q_prev) / h**2
    return q_now, qd, qdd


def tip_of(q):
    return forward_kinematics(*q, h=H, l1=L1, l2=L2)[2]


def run(controller_class, payload, feedforward):
    sim = Sim(controller_class())
    sim.payload = payload
    sim.q = joint_reference(0)[0]
    tips, errors = [], []
    for i in range(int(T_END / DT)):
        q_ref, qd_ref, qdd_ref = joint_reference(sim.t)
        if not feedforward:
            qd_ref, qdd_ref = np.zeros(3), np.zeros(3)
        sim.set_reference(q_ref, qd_ref, qdd_ref)
        sim.step(DT)
        if i % 10 == 0 and sim.t >= T_MEASURE:
            tip = tip_of(sim.q)
            tips.append(tip)
            errors.append(np.linalg.norm(tip - circle(sim.t)))
    return np.array(tips), np.array(errors)


fig = plt.figure(figsize=(12, 5))
rows = []
for k, ff in enumerate([False, True]):
    ax = fig.add_subplot(1, 2, k + 1, projection="3d")
    ref = np.array([circle(t) for t in np.linspace(0, PERIOD, 200)])
    ax.plot(ref[:, 0], ref[:, 1], ref[:, 2], "k--", label="target")
    for payload in [0.0, 1.0]:
        for name, cls in CONTROLLERS.items():
            tips, e = run(cls, payload, ff)
            if payload == 0.0:
                ax.plot(tips[:, 0], tips[:, 1], tips[:, 2], label=name)
            rows.append((name, payload, ff, np.sqrt(np.mean(e**2)) * 100, e.max() * 100))
            print(f"{name:16s} payload {payload:.0f} kg  feedforward {str(ff):5s}  "
                  f"RMS {rows[-1][3]:5.1f} cm   max {rows[-1][4]:5.1f} cm")
    ax.set_title("With feedforward" if ff else "Without feedforward")
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
ax.legend()
fig.tight_layout()
fig.savefig("docs/circle_tracking.png", dpi=150)

with open("docs/results.md", "a") as f:
    f.write("\n### Circle tracking with and without feedforward (4 s per lap)\n\n")
    f.write("| Controller | Payload (kg) | Feedforward | RMS error | Max error |\n|---|---|---|---|---|\n")
    for r in rows:
        f.write(f"| {r[0]} | {r[1]:.0f} | {'yes' if r[2] else 'no'} | {r[3]:.1f} cm | {r[4]:.1f} cm |\n")