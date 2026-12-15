import numpy as np
from armsim.dynamics import mass_matrix, coriolis, gravity

TAU_MAX = np.array([30.0, 80.0, 40.0])   # motor torque limits (Nm)


def wrap(a):
    # Keep angle errors between -pi and pi (go the short way round)
    return (a + np.pi) % (2 * np.pi) - np.pi


class PID:
    def __init__(self, kp=(50, 150, 60), ki=(10, 80, 30), kd=(10, 30, 10), i_max=5.0):
        self.kp, self.ki, self.kd = np.array(kp), np.array(ki), np.array(kd)
        self.i_max = i_max
        self.integral = np.zeros(3)

    def __call__(self, q, qd, q_ref, dt):
        e = wrap(q_ref - q)
        # Anti-windup: the integral can't grow forever
        self.integral = np.clip(self.integral + e * dt, -self.i_max, self.i_max)
        tau = self.kp * e + self.ki * self.integral - self.kd * qd
        return np.clip(tau, -TAU_MAX, TAU_MAX)


class PDGravity:
    def __init__(self, kp=(50, 150, 60), kd=(10, 30, 10)):
        self.kp, self.kd = np.array(kp), np.array(kd)

    def __call__(self, q, qd, q_ref, dt):
        e = wrap(q_ref - q)
        tau = self.kp * e - self.kd * qd + gravity(q)
        return np.clip(tau, -TAU_MAX, TAU_MAX)


class ComputedTorque:
    def __init__(self, wn=5.0, zeta=1.0):
        # Design the response: natural frequency wn (rad/s), damping ratio zeta
        self.kp = wn**2
        self.kd = 2 * zeta * wn

    def __call__(self, q, qd, q_ref, dt):
        e = wrap(q_ref - q)
        qdd_wanted = self.kp * e - self.kd * qd
        tau = mass_matrix(q) @ qdd_wanted + coriolis(q, qd) + gravity(q)
        return np.clip(tau, -TAU_MAX, TAU_MAX)