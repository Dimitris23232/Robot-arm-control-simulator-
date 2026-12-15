import numpy as np
from armsim.dynamics import rk4_step, M2
from armsim.kinematics import inverse_kinematics


class Sim:
    def __init__(self, controller):
        self.controller = controller
        self.payload = 0.0
        self.rng = np.random.default_rng()
        self.reset()

    def reset(self):
        self.q = np.array([0.0, -np.pi / 2, 0.0])
        self.qd = np.zeros(3)
        self.q_ref = self.q.copy()
        self.qd_ref = np.zeros(3)
        self.qdd_ref = np.zeros(3)
        self.tau = np.zeros(3)
        self.t = 0.0

    def set_target(self, x, y, z):
        # A fixed target: no speed, no acceleration
        try:
            self.set_reference(inverse_kinematics(x, y, z), np.zeros(3), np.zeros(3))
            return True
        except ValueError:
            return False

    def set_reference(self, q_ref, qd_ref, qdd_ref):
        self.q_ref = np.array(q_ref)
        self.qd_ref = np.array(qd_ref)
        self.qdd_ref = np.array(qdd_ref)

    def kick(self, size=3.0):
        self.qd = self.qd + self.rng.normal(0, size, 3)

    def step(self, dt=0.001):
        self.tau = self.controller(self.q, self.qd, self.q_ref, dt, self.qd_ref, self.qdd_ref)
        self.q, self.qd = rk4_step(self.q, self.qd, self.tau, dt, m2=M2 + self.payload)
        self.t += dt