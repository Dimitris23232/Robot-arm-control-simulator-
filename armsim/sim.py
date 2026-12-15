import numpy as np
from armsim.dynamics import rk4_step, M2
from armsim.kinematics import inverse_kinematics


class Sim:
    def __init__(self, controller):
        self.controller = controller
        self.payload = 0.0                 # extra kg at the tip (controller doesn't know)
        self.rng = np.random.default_rng()
        self.reset()

    def reset(self):
        self.q = np.array([0.0, -np.pi / 2, 0.0])   # hanging down
        self.qd = np.zeros(3)
        self.q_ref = self.q.copy()
        self.tau = np.zeros(3)
        self.t = 0.0

    def set_target(self, x, y, z):
        try:
            self.q_ref = np.array(inverse_kinematics(x, y, z))
            return True
        except ValueError:
            return False                   # out of reach: keep the old target

    def kick(self, size=3.0):
        self.qd = self.qd + self.rng.normal(0, size, 3)   # random hit to the speeds

    def step(self, dt=0.001):
        self.tau = self.controller(self.q, self.qd, self.q_ref, dt)
        self.q, self.qd = rk4_step(self.q, self.qd, self.tau, dt, m2=M2 + self.payload)
        self.t += dt