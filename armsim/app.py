import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
from armsim.kinematics import forward_kinematics


def arm_points(t1, t2, t3):
    shoulder, elbow, tip = forward_kinematics(np.radians(t1), np.radians(t2), np.radians(t3))
    return np.array([[0, 0, 0], shoulder, elbow, tip])


fig = plt.figure(figsize=(7, 7))
ax = fig.add_subplot(projection="3d")
fig.subplots_adjust(bottom=0.25)          # leave room for sliders

p = arm_points(0, 0, 0)
line, = ax.plot(p[:, 0], p[:, 1], p[:, 2], "o-", linewidth=4)

ax.set_xlim(-2, 2); ax.set_ylim(-2, 2); ax.set_zlim(0, 2.5)
ax.set_box_aspect((4, 4, 2.5))
ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")

# One slider per joint: [left, bottom, width, height]
s1 = Slider(fig.add_axes([0.2, 0.14, 0.6, 0.03]), "base θ1",     -180, 180, valinit=0)
s2 = Slider(fig.add_axes([0.2, 0.09, 0.6, 0.03]), "shoulder θ2", -90,  90,  valinit=0)
s3 = Slider(fig.add_axes([0.2, 0.04, 0.6, 0.03]), "elbow θ3",    -150, 150, valinit=0)


def update(_):
    p = arm_points(s1.val, s2.val, s3.val)
    line.set_data_3d(p[:, 0], p[:, 1], p[:, 2])
    fig.canvas.draw_idle()


for s in (s1, s2, s3):
    s.on_changed(update)

plt.show()