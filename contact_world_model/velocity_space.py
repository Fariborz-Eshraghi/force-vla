"""Pure math for the safety filter's 6-DOF Cartesian velocity-space correction.

Implements only the reference-velocity + spherical-coordinate-residual DECOMPOSITION cited
from Nazari et al., "Bioinspired trajectory modulation for effective slip control in robot
manipulation" (Nature Machine Intelligence, 2025) -- not any of that paper's learned or
predictive machinery. No model, no prediction, no MPC: every function here is a deterministic,
stateless coordinate transform, reused for both linear velocity v=[Vx,Vy,Vz] and angular
velocity w=[Wx,Wy,Wz] since the spherical decomposition is identical for both.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = [
    "VelocityResidual",
    "cartesian_to_spherical",
    "spherical_to_cartesian",
    "wrap_angle",
    "velocity_from_delta",
    "delta_from_velocity",
]


def cartesian_to_spherical(vec: np.ndarray, eps: float = 1e-9) -> tuple[float, float, float]:
    """vec: a 3-vector [x, y, z] -> (rho, theta, phi).

    rho = ||vec||, theta = atan2(y, x) in (-pi, pi], phi = acos(clip(z/rho, -1, 1)) in [0, pi].
    For rho < eps (including the exact-zero vector), direction is undefined -- returns
    (0.0, 0.0, 0.0) by convention rather than evaluating atan2(0, 0)/acos(nan/0)."""
    vec = np.asarray(vec, dtype=np.float64).reshape(3)
    rho = float(np.linalg.norm(vec))
    if rho < eps:
        return 0.0, 0.0, 0.0
    x, y, z = vec
    theta = float(np.arctan2(y, x))
    phi = float(np.arccos(np.clip(z / rho, -1.0, 1.0)))
    return rho, theta, phi


def spherical_to_cartesian(rho: float, theta: float, phi: float) -> np.ndarray:
    """Inverse of `cartesian_to_spherical`. `rho` is clamped to >= 0 -- a negative magnitude
    has no physical meaning here (see safety_filter.py's note on why this never fires for the
    currently-calibrated [0, 1] tier scale range, and the test that pins the behavior if it
    ever did)."""
    rho = max(0.0, float(rho))
    sin_phi = np.sin(phi)
    return np.array(
        [rho * sin_phi * np.cos(theta), rho * sin_phi * np.sin(theta), rho * np.cos(phi)],
        dtype=np.float64,
    )


def wrap_angle(theta: float) -> float:
    """Wraps any angle (radians) to (-pi, pi] via atan2(sin, cos) -- numerically robust at the
    +/-pi branch cut, unlike a raw modulo. Unused by the current magnitude-only residual
    (d_theta is always 0.0 today, see safety_filter.py); this is the utility a future
    directional residual would need, exercised directly by tests."""
    return float(np.arctan2(np.sin(theta), np.cos(theta)))


@dataclass(frozen=True)
class VelocityResidual:
    """Spherical-coordinate correction applied to a reference Cartesian velocity: v = linear
    (translation) velocity, w = angular (rotation-vector) velocity. Today only d_rho_v/d_rho_w
    are ever non-zero (see `ContactAwareSafetyFilter._compute_velocity_residual`) -- the
    d_theta_*/d_phi_* fields exist as the extension point for a future directional residual."""

    d_rho_v: float
    d_theta_v: float
    d_phi_v: float
    d_rho_w: float
    d_theta_w: float
    d_phi_w: float


def velocity_from_delta(delta: np.ndarray, dt: float) -> np.ndarray:
    """delta / dt. `dt` must be the fixed control-tick duration (seconds), > 0."""
    if dt <= 0:
        raise ValueError(f"dt must be positive, got {dt}")
    return np.asarray(delta, dtype=np.float64) / dt


def delta_from_velocity(velocity: np.ndarray, dt: float) -> np.ndarray:
    """velocity * dt. Inverse of `velocity_from_delta`."""
    return np.asarray(velocity, dtype=np.float64) * dt
