import numpy as np
import matplotlib.pyplot as plt
from armsim.dynamics import rk4_step
from armsim.kinematics import inverse_kinematics
from armsim.controllers import PID, PDGravity, ComputedTorque

DT = 0.001
T_END = 4.0
q_ref = np.array(inverse_kinematics(1.0, 0.5, 1.2))   # the target pose


def simulate(controller):
    q = np.array([0.0, -np.pi / 2, 0.0])   # start hanging straight down
    qd = np.zeros(3)
    times, qs, taus = [], [], []
    for i in range(int(T_END / DT)):
        tau = controller(q, qd, q_ref, DT)
        q, qd = rk4_step(q, qd, tau, DT)
        times.append(i * DT); qs.append(q.copy()); taus.append(tau)
    return np.array(times), np.array(qs), np.array(taus)


controllers = {"PID": PID(), "PD + gravity": PDGravity(), "Computed torque": ComputedTorque()}
names = ["base θ1", "shoulder θ2", "elbow θ3"]

fig, axes = plt.subplots(3, 2, figsize=(11, 8), sharex=True)
for label, ctrl in controllers.items():
    t, qs, taus = simulate(ctrl)
    for j in range(3):
        axes[j, 0].plot(t, np.degrees(qs[:, j]), label=label)
        axes[j, 1].plot(t, taus[:, j], label=label)

for j in range(3):
    axes[j, 0].axhline(np.degrees(q_ref[j]), color="k", linestyle="--", label="target")
    axes[j, 0].set_ylabel(f"{names[j]} (deg)")
    axes[j, 1].set_ylabel("torque (Nm)")
axes[0, 0].legend()
axes[0, 0].set_title("Joint angles")
axes[0, 1].set_title("Motor torques")
axes[2, 0].set_xlabel("time (s)"); axes[2, 1].set_xlabel("time (s)")
fig.tight_layout()
plt.show()