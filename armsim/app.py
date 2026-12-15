import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
from armsim.kinematics import forward_kinematics, inverse_kinematics

fig = plt.figure(figsize=(7, 7))
ax = fig.add_subplot(projection="3d")
fig.subplots_adjust(bottom=0.25)

line, = ax.plot([], [], [], "o-", linewidth=4)
target_dot, = ax.plot([], [], [], "rx", markersize=12)

ax.set_xlim(-2, 2); ax.set_ylim(-2, 2); ax.set_zlim(0, 2.5)
ax.set_box_aspect((4, 4, 2.5))
ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")

sx = Slider(fig.add_axes([0.2, 0.14, 0.6, 0.03]), "target x", -1.8, 1.8, valinit=1.0)
sy = Slider(fig.add_axes([0.2, 0.09, 0.6, 0.03]), "target y", -1.8, 1.8, valinit=0.5)
sz = Slider(fig.add_axes([0.2, 0.04, 0.6, 0.03]), "target z", 0.0, 2.3, valinit=1.2)


def update(_):
    x, y, z = sx.val, sy.val, sz.val
    target_dot.set_data_3d([x], [y], [z])
    try:
        angles = inverse_kinematics(x, y, z)
    except ValueError:
        ax.set_title("Out of reach", color="red")
    else:
        shoulder, elbow, tip = forward_kinematics(*angles)
        p = np.array([[0, 0, 0], shoulder, elbow, tip])
        line.set_data_3d(p[:, 0], p[:, 1], p[:, 2])
        ax.set_title("")
    fig.canvas.draw_idle()


for s in (sx, sy, sz):
    s.on_changed(update)
update(None)

plt.show()