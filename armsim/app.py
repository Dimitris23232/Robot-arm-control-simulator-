from collections import deque
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, RadioButtons, Button
from matplotlib.animation import FuncAnimation
from armsim.kinematics import forward_kinematics
from armsim.dynamics import H, L1, L2
from armsim.controllers import PID, PDGravity, ComputedTorque, TAU_MAX
from armsim.sim import Sim

DT = 0.001
STEPS_PER_FRAME = 33
HISTORY = 150          # frames kept in the plots (~5 s)
TRAIL = 60             # tip positions kept in the trail (~2 s)
CONTROLLERS = {"PID": PID, "PD + gravity": PDGravity, "Computed torque": ComputedTorque}

sim = Sim(ComputedTorque())


def fk(q):
    return forward_kinematics(*q, h=H, l1=L1, l2=L2)


# ---------- 3D view ----------
fig = plt.figure(figsize=(12, 7))
ax = fig.add_axes([0.0, 0.25, 0.6, 0.73], projection="3d")
arm_line, = ax.plot([], [], [], "o-", linewidth=4)
trail_line, = ax.plot([], [], [], "-", linewidth=1, alpha=0.5)
target_dot, = ax.plot([], [], [], "rx", markersize=12)
ax.set_xlim(-2, 2); ax.set_ylim(-2, 2); ax.set_zlim(-1.5, 2.5)
ax.set_box_aspect((4, 4, 4))
ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")

# ---------- live plots ----------
ax_err = fig.add_axes([0.68, 0.36, 0.29, 0.17])
ax_err.set_ylabel("tip error (m)"); ax_err.set_ylim(0, 1.5)
err_line, = ax_err.plot([], [])

ax_tau = fig.add_axes([0.68, 0.08, 0.29, 0.22])
ax_tau.set_ylabel("torque (Nm)"); ax_tau.set_xlabel("time (s)")
ax_tau.set_ylim(-TAU_MAX.max() * 1.1, TAU_MAX.max() * 1.1)
tau_lines = [ax_tau.plot([], [], label=n)[0] for n in ("base", "shoulder", "elbow")]
ax_tau.legend(loc="upper left", fontsize=7)

times = deque(maxlen=HISTORY)
errors = deque(maxlen=HISTORY)
torques = deque(maxlen=HISTORY)
trail = deque(maxlen=TRAIL)

# ---------- sliders ----------
sx = Slider(fig.add_axes([0.12, 0.17, 0.43, 0.03]), "target x", -1.8, 1.8, valinit=1.0)
sy = Slider(fig.add_axes([0.12, 0.12, 0.43, 0.03]), "target y", -1.8, 1.8, valinit=0.5)
sz = Slider(fig.add_axes([0.12, 0.07, 0.43, 0.03]), "target z", -1.0, 2.3, valinit=1.2)
sp = Slider(fig.add_axes([0.12, 0.02, 0.43, 0.03]), "payload kg", 0.0, 3.0, valinit=0.0)

# ---------- controller choice and buttons ----------
radio = RadioButtons(fig.add_axes([0.68, 0.74, 0.29, 0.18]), list(CONTROLLERS), active=2)
kick_btn = Button(fig.add_axes([0.68, 0.62, 0.14, 0.07]), "Kick")
reset_btn = Button(fig.add_axes([0.83, 0.62, 0.14, 0.07]), "Reset")


def on_target(_):
    ok = sim.set_target(sx.val, sy.val, sz.val)
    target_dot.set_data_3d([sx.val], [sy.val], [sz.val])
    ax.set_title("" if ok else "Out of reach", color="red")


def on_payload(val):
    sim.payload = val


def on_controller(label):
    sim.controller = CONTROLLERS[label]()


def on_kick(_):
    sim.kick()


def on_reset(_):
    sim.reset()
    for d in (times, errors, torques, trail):
        d.clear()
    on_target(None)


for s in (sx, sy, sz):
    s.on_changed(on_target)
sp.on_changed(on_payload)
radio.on_clicked(on_controller)
kick_btn.on_clicked(on_kick)
reset_btn.on_clicked(on_reset)
on_target(None)


# ---------- animation ----------
def frame(_):
    for _ in range(STEPS_PER_FRAME):
        sim.step(DT)

    shoulder, elbow, tip = fk(sim.q)
    _, _, target_tip = fk(sim.q_ref)

    # arm and trail
    p = np.array([[0, 0, 0], shoulder, elbow, tip])
    arm_line.set_data_3d(p[:, 0], p[:, 1], p[:, 2])
    trail.append(tip)
    tr = np.array(trail)
    trail_line.set_data_3d(tr[:, 0], tr[:, 1], tr[:, 2])

    # live plots
    times.append(sim.t)
    errors.append(np.linalg.norm(tip - target_tip))
    torques.append(sim.tau)
    t = list(times)
    err_line.set_data(t, errors)
    tq = np.array(torques)
    for j in range(3):
        tau_lines[j].set_data(t, tq[:, j])
    for a in (ax_err, ax_tau):
        a.set_xlim(max(0, sim.t - 5), max(5, sim.t))

    return arm_line, trail_line, err_line, *tau_lines


anim = FuncAnimation(fig, frame, interval=33, cache_frame_data=False)
plt.show()