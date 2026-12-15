import numpy as np
import pytest
from armsim.dynamics import rk4_step
from armsim.kinematics import inverse_kinematics
from armsim.controllers import PID, PDGravity, ComputedTorque


@pytest.mark.parametrize("controller", [PID(), PDGravity(), ComputedTorque()])
def test_controller_reaches_target(controller):
    q_ref = np.array(inverse_kinematics(1.0, 0.5, 1.2))
    q, qd = np.array([0.0, -np.pi / 2, 0.0]), np.zeros(3)
    for _ in range(6000):                      # 6 s
        tau = controller(q, qd, q_ref, 0.001)
        q, qd = rk4_step(q, qd, tau, 0.001)
    assert q == pytest.approx(q_ref, abs=np.radians(1))   # within 1°