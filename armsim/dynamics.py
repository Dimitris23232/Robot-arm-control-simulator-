import numpy as np

# Arm parameters
H, L1, L2 = 0.5, 1.0, 0.8     # post height, link lengths (m)
M1, M2 = 1.0, 1.0             # point masses at elbow and tip (kg)
I_BASE = 0.05                 # base inertia, so M never becomes singular
G = 9.81                      # gravity (m/s^2)
B = np.zeros(3)               # joint friction (0 = none)


def mass_matrix(q):
    t1, t2, t3 = q
    r_elbow = L1 * np.cos(t2)
    r_tip = L1 * np.cos(t2) + L2 * np.cos(t2 + t3)
    c3 = np.cos(t3)
    M = np.zeros((3, 3))
    M[0, 0] = I_BASE + M1 * r_elbow**2 + M2 * r_tip**2       # spinning the base
    M[1, 1] = M1 * L1**2 + M2 * (L1**2 + L2**2 + 2 * L1 * L2 * c3)
    M[1, 2] = M[2, 1] = M2 * (L2**2 + L1 * L2 * c3)
    M[2, 2] = M2 * L2**2
    return M


def gravity(q):
    t1, t2, t3 = q
    return np.array([
        0.0,                                                       # turning the base doesn't change height
        (M1 + M2) * G * L1 * np.cos(t2) + M2 * G * L2 * np.cos(t2 + t3),
        M2 * G * L2 * np.cos(t2 + t3),
    ])


def coriolis(q, qd, eps=1e-6):
    # C(q, qd) @ qd, computed from how M changes with q
    dM = np.zeros((3, 3, 3))
    for k in range(3):
        dq = np.zeros(3); dq[k] = eps
        dM[k] = (mass_matrix(q + dq) - mass_matrix(q - dq)) / (2 * eps)
    term1 = np.einsum("kij,j,k->i", dM, qd, qd)
    term2 = np.einsum("ijk,j,k->i", dM, qd, qd)
    return term1 - 0.5 * term2


def forward_dynamics(q, qd, tau):
    # Solve M qdd = tau - C qd - g - B qd for the accelerations
    rhs = tau - coriolis(q, qd) - gravity(q) - B * qd
    return np.linalg.solve(mass_matrix(q), rhs)


def rk4_step(q, qd, tau, dt):
    def f(q, qd):
        return qd, forward_dynamics(q, qd, tau)
    k1q, k1v = f(q, qd)
    k2q, k2v = f(q + dt/2 * k1q, qd + dt/2 * k1v)
    k3q, k3v = f(q + dt/2 * k2q, qd + dt/2 * k2v)
    k4q, k4v = f(q + dt * k3q, qd + dt * k3v)
    q_new = q + dt/6 * (k1q + 2*k2q + 2*k3q + k4q)
    qd_new = qd + dt/6 * (k1v + 2*k2v + 2*k3v + k4v)
    return q_new, qd_new


def energy(q, qd):
    t1, t2, t3 = q
    kinetic = 0.5 * qd @ mass_matrix(q) @ qd
    z_elbow = H + L1 * np.sin(t2)
    z_tip = z_elbow + L2 * np.sin(t2 + t3)
    potential = M1 * G * z_elbow + M2 * G * z_tip
    return kinetic + potential


if __name__ == "__main__":
    q = np.array([0.0, 0.5, 0.0])     # arm tilted up a bit
    qd = np.array([1.0, 0.0, 0.0])    # base spinning
    tau = np.zeros(3)                 # no motors
    E0 = energy(q, qd)
    for _ in range(10_000):           # 10 s at dt = 1 ms
        q, qd = rk4_step(q, qd, tau, 0.001)
    E1 = energy(q, qd)
    print("energy start:", E0, " end:", E1)
    print("drift (%):", 100 * abs(E1 - E0) / abs(E0))