import numpy as np
import pytest
from armsim import dynamics
from armsim.dynamics import mass_matrix, rk4_step, energy
from armsim.kinematics import forward_kinematics


def test_mass_matrix_symmetric_positive_definite():
    rng = np.random.default_rng(0)
    for _ in range(100):
        M = mass_matrix(rng.uniform(-np.pi, np.pi, size=3))
        assert M == pytest.approx(M.T)                # symmetric
        assert np.all(np.linalg.eigvalsh(M) > 0)     # positive definite


def test_energy_is_conserved():
    q, qd = np.array([0.0, 0.5, 0.0]), np.array([1.0, 0.0, 0.0])
    E0 = energy(q, qd)
    for _ in range(10_000):
        q, qd = rk4_step(q, qd, np.zeros(3), 0.001)
    assert abs(energy(q, qd) - E0) / abs(E0) < 0.001   # under 0.1 %


def test_friction_makes_arm_hang_down(monkeypatch):
    monkeypatch.setattr(dynamics, "B", np.full(3, 3.0))   # turn friction on
    q, qd = np.array([0.0, 0.5, 0.0]), np.array([1.0, 0.0, 0.0])
    for _ in range(20_000):                                # 20 s
        q, qd = rk4_step(q, qd, np.zeros(3), 0.001)
    _, _, tip = forward_kinematics(*q, h=dynamics.H, l1=dynamics.L1, l2=dynamics.L2)
    assert tip == pytest.approx([0, 0, dynamics.H - dynamics.L1 - dynamics.L2], abs=0.01)