import numpy as np
from armsim.dynamics import mass_matrix, coriolis, gravity

TAU_MAX = np.array([30.0, 80.0, 40.0])   # motor torque limits (Nm)


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def _zeros_if_none(x):
    return np.zeros(3) if x is None else np.asarray(x)


class PID:
    def __init__(self, kp=(50, 150, 60), ki=(10, 80, 30), kd=(10, 30, 10), i_max=5.0):
        self.kp, self.ki, self.kd = np.array(kp), np.array(ki), np.array(kd)
        self.i_max = i_max
        self.integral = np.zeros(3)

    def __call__(self, q, qd, q_ref, dt, qd_ref=None, qdd_ref=None):
        qd_ref = _zeros_if_none(qd_ref)
        e = wrap(q_ref - q)
        self.integral = np.clip(self.integral + e * dt, -self.i_max, self.i_max)
        tau = self.kp * e + self.ki * self.integral + self.kd * (qd_ref - qd)
        return np.clip(tau, -TAU_MAX, TAU_MAX)


class PDGravity:
    def __init__(self, kp=(50, 150, 60), kd=(10, 30, 10)):
        self.kp, self.kd = np.array(kp), np.array(kd)

    def __call__(self, q, qd, q_ref, dt, qd_ref=None, qdd_ref=None):
        qd_ref = _zeros_if_none(qd_ref)
        e = wrap(q_ref - q)
        tau = self.kp * e + self.kd * (qd_ref - qd) + gravity(q)
        return np.clip(tau, -TAU_MAX, TAU_MAX)


class ComputedTorque:
    def __init__(self, wn=5.0, zeta=1.0):
        self.kp = wn**2
        self.kd = 2 * zeta * wn

    def __call__(self, q, qd, q_ref, dt, qd_ref=None, qdd_ref=None):
        qd_ref, qdd_ref = _zeros_if_none(qd_ref), _zeros_if_none(qdd_ref)
        e = wrap(q_ref - q)
        # feedforward (qdd_ref) + feedback (spring and damper on the error)
        qdd_wanted = qdd_ref + self.kp * e + self.kd * (qd_ref - qd)
        tau = mass_matrix(q) @ qdd_wanted + coriolis(q, qd) + gravity(q)
        return np.clip(tau, -TAU_MAX, TAU_MAX)