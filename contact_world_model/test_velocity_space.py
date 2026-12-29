"""Unit tests for the pure spherical/Cartesian velocity-space conversion utilities."""
import math

import numpy as np
import pytest

from contact_world_model.velocity_space import (
    cartesian_to_spherical,
    delta_from_velocity,
    spherical_to_cartesian,
    velocity_from_delta,
    wrap_angle,
)


def test_round_trip_random_vectors():
    rng = np.random.default_rng(0)
    for _ in range(200):
        vec = rng.normal(scale=3.0, size=3)  # includes negative components
        rho, theta, phi = cartesian_to_spherical(vec)
        reconstructed = spherical_to_cartesian(rho, theta, phi)
        np.testing.assert_allclose(reconstructed, vec, atol=1e-9)


def test_zero_and_near_zero_vector_safety():
    for vec in (np.zeros(3), np.array([1e-12, -1e-12, 0.0])):
        rho, theta, phi = cartesian_to_spherical(vec)
        assert (rho, theta, phi) == (0.0, 0.0, 0.0)
        assert np.all(np.isfinite(spherical_to_cartesian(rho, theta, phi)))
    # the zero vector round-trips to the zero vector
    np.testing.assert_allclose(
        spherical_to_cartesian(*cartesian_to_spherical(np.zeros(3))), np.zeros(3)
    )


def test_pure_axis_unit_vectors_exact_angles():
    cases = {
        (1.0, 0.0, 0.0): (1.0, 0.0, math.pi / 2),
        (0.0, 1.0, 0.0): (1.0, math.pi / 2, math.pi / 2),
        (0.0, 0.0, 1.0): (1.0, None, 0.0),  # theta undefined on the pole; don't assert it
        (0.0, 0.0, -1.0): (1.0, None, math.pi),
    }
    for vec, (rho_exp, theta_exp, phi_exp) in cases.items():
        rho, theta, phi = cartesian_to_spherical(np.array(vec))
        assert rho == pytest.approx(rho_exp, abs=1e-9)
        if theta_exp is not None:
            assert theta == pytest.approx(theta_exp, abs=1e-9)
        assert phi == pytest.approx(phi_exp, abs=1e-9)


def test_wrap_angle_boundary():
    assert wrap_angle(math.pi) == pytest.approx(math.pi, abs=1e-9)
    # -pi and +pi are the same angle; atan2-based wrapping may return either at this exact
    # boundary (which one is a floating-point rounding artifact, not a meaningful choice) --
    # only the magnitude is a real invariant here.
    assert abs(wrap_angle(-math.pi)) == pytest.approx(math.pi, abs=1e-9)
    assert wrap_angle(math.pi + 0.001) == pytest.approx(-math.pi + 0.001, abs=1e-9)
    assert wrap_angle(3 * math.pi) == pytest.approx(math.pi, abs=1e-9)
    rng = np.random.default_rng(1)
    for theta in rng.uniform(-50, 50, size=200):
        wrapped = wrap_angle(float(theta))
        assert -math.pi - 1e-9 <= wrapped <= math.pi + 1e-9


def test_acos_clamp_handles_fp_overshoot():
    # z/rho can float-point-compute to slightly above 1.0 for a near-pure-z vector.
    vec = np.array([1e-9, 1e-9, 1.0])
    rho, theta, phi = cartesian_to_spherical(vec)
    assert np.isfinite(phi)
    assert phi == pytest.approx(0.0, abs=1e-6)


def test_velocity_delta_round_trip():
    rng = np.random.default_rng(2)
    for _ in range(50):
        delta = rng.normal(size=3)
        dt = float(rng.uniform(1e-3, 2.0))
        v = velocity_from_delta(delta, dt)
        back = delta_from_velocity(v, dt)
        np.testing.assert_allclose(back, delta, atol=1e-9)


def test_velocity_from_delta_rejects_nonpositive_dt():
    with pytest.raises(ValueError):
        velocity_from_delta(np.zeros(3), 0.0)
    with pytest.raises(ValueError):
        velocity_from_delta(np.zeros(3), -0.1)


def test_rho_clamped_nonnegative():
    result = spherical_to_cartesian(-1.0, 0.0, 0.0)
    np.testing.assert_allclose(result, np.zeros(3))
