import numpy as np
import matplotlib
matplotlib.use("Agg")                      # no window, just save files
import matplotlib.pyplot as plt
from armsim.sim import Sim
from armsim.kinematics import forward_kinematics
from armsim.dynamics import H, L1, L2
from armsim.controllers import PID, PDGravity, ComputedTorque

DT = 0.001
T_END = 5.0
TOL = 0.02                                 # "arrived" = tip within 2 cm
CONTROLLERS = {"PID": PID, "PD + gravity": PDGravity, "Computed torque": ComputedTorque}
PAYLOADS = [0.0, 1.0]


def tip_of(q):
    return forward_kinematics(*q, h=H, l1=L1, l2=L2)[2]


def run(controller_class, payload):
    sim = Sim(controller_class())
    sim.payload = payload
    sim.set_target(1.0, 0.5, 1.2)
    target = tip_of(sim.q_ref)
    times, errors = [], []
    for i in range(int(T_END / DT)):
        sim.step(DT)
        if i % 10 == 0:                    # record every 10 ms
            times.append(sim.t)
            errors.append(np.linalg.norm(tip_of(sim.q) - target))
    return np.array(times), np.array(errors)


def settling_time(t, e):
    outside = np.where(e > TOL)[0]
    if len(outside) == 0:
        return 0.0
    if outside[-1] == len(e) - 1:
        return None                        # never settled
    return t[outside[-1] + 1]


fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
rows = []
for ax, payload in zip(axes, PAYLOADS):
    for name, cls in CONTROLLERS.items():
        t, e = run(cls, payload)
        ax.plot(t, e * 100, label=name)
        ts = settling_time(t, e)
        rows.append((name, payload,
                     "never" if ts is None else f"{ts:.2f} s",
                     f"{e[-1] * 1000:.1f} mm",
                     f"{np.sqrt(np.mean(e**2)) * 100:.1f} cm"))
    ax.axhline(TOL * 100, color="k", linestyle="--", linewidth=1)
    ax.set_title(f"Payload {payload:.0f} kg (unknown to controller)")
    ax.set_xlabel("time (s)")
axes[0].set_ylabel("tip error (cm)")
axes[0].legend()
fig.tight_layout()
fig.savefig("docs/step_response.png", dpi=150)

with open("docs/results.md", "w") as f:
    f.write("| Controller | Payload (kg) | Settling time (2 cm) | Final error | RMS error |\n")
    f.write("|---|---|---|---|---|\n")
    for r in rows:
        f.write(f"| {r[0]} | {r[1]:.0f} | {r[2]} | {r[3]} | {r[4]} |\n")

print(open("docs/results.md").read())