import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from armsim.kinematics import forward_kinematics
from armsim.dynamics import rk4_step, H, L1, L2

q = np.array([0.0, 0.5, 0.0])     # starting angles
qd = np.array([1.0, 0.0, 0.0])    # base spinning
tau = np.zeros(3)                 # no motors
DT = 0.001                        # physics step: 1 ms
STEPS_PER_FRAME = 33              # ~30 frames per second

fig = plt.figure(figsize=(7, 7))
ax = fig.add_subplot(projection="3d")
line, = ax.plot([], [], [], "o-", linewidth=4)
ax.set_xlim(-2, 2); ax.set_ylim(-2, 2); ax.set_zlim(-1.5, 2.5)
ax.set_box_aspect((4, 4, 4))
ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")


def frame(_):
    global q, qd
    for _ in range(STEPS_PER_FRAME):
        q, qd = rk4_step(q, qd, tau, DT)
    shoulder, elbow, tip = forward_kinematics(*q, h=H, l1=L1, l2=L2)
    p = np.array([[0, 0, 0], shoulder, elbow, tip])
    line.set_data_3d(p[:, 0], p[:, 1], p[:, 2])
    return line,


anim = FuncAnimation(fig, frame, interval=33, cache_frame_data=False)
plt.show()