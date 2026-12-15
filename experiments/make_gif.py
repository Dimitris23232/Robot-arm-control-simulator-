from collections import deque
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from armsim.sim import Sim
from armsim.kinematics import forward_kinematics, inverse_kinematics
from armsim.dynamics import H, L1, L2
from armsim.controllers import ComputedTorque

DT = 0.001
FPS = 20
STEPS_PER_FRAME = int(1 / (FPS * DT))      # 50 physics steps per frame
SECONDS = 8
PAYLOAD_AT = 4.0                           # hidden payload appears here
PERIOD, RADIUS = 4.0, 0.4
CENTER = np.array([1.0, 0.0, 1.0])
TILT = np.radians(30)
U = np.array([0.0, 1.0, 0.0])
V = np.array([-np.sin(TILT), 0.0, np.cos(TILT)])


def circle(t):
    phi = 2 * np.pi * t / PERIOD
    return CENTER + RADIUS * (np.cos(phi) * U + np.sin(phi) * V)


def joint_reference(t, h=1e-3):
    qp, q0, qn = (np.array(inverse_kinematics(*circle(s))) for s in (t - h, t, t + h))
    return q0, (qn - qp) / (2 * h), (qn - 2 * q0 + qp) / h**2


def fk(q):
    return forward_kinematics(*q, h=H, l1=L1, l2=L2)


sim = Sim(ComputedTorque())
sim.q, sim.qd, _ = joint_reference(0)
trail = deque(maxlen=40)

fig = plt.figure(figsize=(6, 6))
ax = fig.add_subplot(projection="3d")
ref = np.array([circle(t) for t in np.linspace(0, PERIOD, 200)])
ax.plot(ref[:, 0], ref[:, 1], ref[:, 2], "k--", linewidth=1)
arm_line, = ax.plot([], [], [], "o-", linewidth=5, color="tab:blue")
trail_line, = ax.plot([], [], [], "-", linewidth=2, color="tab:orange")
target_dot, = ax.plot([], [], [], "rx", markersize=10)
ax.set_xlim(-0.5, 2); ax.set_ylim(-1.25, 1.25); ax.set_zlim(0, 2.5)
ax.set_box_aspect((1, 1, 1))
ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
title = ax.set_title("")


def frame(i):
    for _ in range(STEPS_PER_FRAME):
        sim.payload = 1.0 if sim.t >= PAYLOAD_AT else 0.0
        sim.set_reference(*joint_reference(sim.t))
        sim.step(DT)
    shoulder, elbow, tip = fk(sim.q)
    p = np.array([[0, 0, 0], shoulder, elbow, tip])
    arm_line.set_data_3d(p[:, 0], p[:, 1], p[:, 2])
    trail.append(tip)
    tr = np.array(trail)
    trail_line.set_data_3d(tr[:, 0], tr[:, 1], tr[:, 2])
    tgt = circle(sim.t)
    target_dot.set_data_3d([tgt[0]], [tgt[1]], [tgt[2]])
    err = np.linalg.norm(tip - tgt) * 100
    label = "Hidden 1 kg payload" if sim.payload else "Perfect model"
    title.set_text(f"Computed torque + feedforward\n{label}: error {err:4.1f} cm")
    ax.view_init(elev=20, azim=-60 + i * 0.75)      # slowly turn the camera
    return arm_line, trail_line, target_dot


anim = FuncAnimation(fig, frame, frames=SECONDS * FPS)
anim.save("docs/demo.gif", writer=PillowWriter(fps=FPS), dpi=80)
print("Saved docs/demo.gif")