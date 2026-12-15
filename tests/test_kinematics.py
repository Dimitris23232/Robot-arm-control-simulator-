import numpy as np
import pytest
from armsim.kinematics import forward_kinematics, inverse_kinematics


def test_all_zero_points_along_x():
    shoulder, elbow, tip = forward_kinematics(0, 0, 0)
    assert shoulder == pytest.approx([0, 0, 0.5])
    assert elbow == pytest.approx([1.0, 0, 0.5])
    assert tip == pytest.approx([1.8, 0, 0.5])


def test_shoulder_90_points_straight_up():
    shoulder, elbow, tip = forward_kinematics(0, np.pi / 2, 0)
    assert elbow == pytest.approx([0, 0, 1.5])
    assert tip == pytest.approx([0, 0, 2.3])


def test_base_90_points_along_y():
    shoulder, elbow, tip = forward_kinematics(np.pi / 2, 0, 0)
    assert elbow == pytest.approx([0, 1.0, 0.5])
    assert tip == pytest.approx([0, 1.8, 0.5])


def test_link_lengths_are_kept():
    # For random angles, each link should keep its length
    rng = np.random.default_rng(0)
    for _ in range(100):
        angles = rng.uniform(-np.pi, np.pi, size=3)
        shoulder, elbow, tip = forward_kinematics(*angles)
        assert np.linalg.norm(elbow - shoulder) == pytest.approx(1.0)
        assert np.linalg.norm(tip - elbow) == pytest.approx(0.8)
        
def test_ik_round_trip():
    # Random angles -> FK gives a tip -> IK -> FK must give the same tip
    rng = np.random.default_rng(1)
    for _ in range(100):
        angles = rng.uniform(-np.pi, np.pi, size=3)
        _, _, tip = forward_kinematics(*angles)
        new_angles = inverse_kinematics(*tip)
        _, _, new_tip = forward_kinematics(*new_angles)
        assert new_tip == pytest.approx(tip)


def test_ik_out_of_reach():
    with pytest.raises(ValueError):
        inverse_kinematics(5, 0, 0.5)