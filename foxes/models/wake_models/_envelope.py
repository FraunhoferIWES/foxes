"""Shared calculations for wake envelope radii."""

from __future__ import annotations

import numpy as np

from foxes.core import AxialInductionModel


def expansion_at_cap(
    induction: AxialInductionModel | str, ct_max: float = 1.0, limit: float = np.inf
) -> float:
    """Bound the square root of the rotor expansion factor.

    Parameters
    ----------
    induction
        Configured axial induction model.
    ct_max
        Upper bound on the thrust coefficient.
    limit
        Upper limit applied to the expansion factor before taking its square
        root.

    Returns
    -------
    expansion
        Square root of the bounded expansion factor. Return the square root
        of ``limit`` if no induction bound is available or it reaches one half.
    """
    assert not isinstance(induction, str), (
        "Initialize induction before bounding expansion"
    )
    bound = induction.ct2a_upper_bound(ct_max)
    if bound is None:
        return float(np.sqrt(limit))
    a = float(bound)
    if a >= 0.5:
        return float(np.sqrt(limit))
    return float(np.sqrt(min((1 - a) / (1 - 2 * a), limit)))


def line_radius(x: np.ndarray, offset: np.ndarray, slope: float) -> np.ndarray:
    """Evaluate a linearly growing envelope radius.

    Parameters
    ----------
    x
        Nonnegative downstream distances in metres.
    offset
        Initial radii in metres, aligned with ``x``.
    slope
        Dimensionless growth rate. Positive infinity denotes unbounded growth.

    Returns
    -------
    radius
        Radius in metres for each distance. At the rotor plane the radius
        is ``offset``, even when growth is unbounded.
    """
    if np.isposinf(slope):
        return np.where(x > 0, np.inf, offset)
    return offset + slope * x


def park_radius(
    x: np.ndarray,
    D: np.ndarray,
    offset: np.ndarray,
    growth: float,
    ct_max: float = 1.0,
    amb_ti_min: float = 0.001,
    c1: float = 1.5,
    c2: float = 0.8,
) -> np.ndarray:
    """Bound the radius of a wake that follows the TurbOPark growth law.

    Parameters
    ----------
    x
        Nonnegative downstream distances in metres.
    D
        Positive rotor diameters in metres, aligned with ``x``.
    offset
        Initial radii in metres, aligned with ``x``.
    growth
        Dimensionless multiplier for integrated growth, including any factor
        needed to convert the model width to the envelope radius.
    ct_max
        Positive upper bound on the thrust coefficient.
    amb_ti_min
        Lower bound on ambient turbulence intensity as a fraction.
    c1
        Positive coefficient of the distance-independent term of the growth law.
    c2
        Positive coefficient of the distance-dependent term of the growth law.

    Returns
    -------
    radius
        Radius in metres for each distance. Growth is largest at the thrust
        cap and the ambient TI lower bound. If growth is nonzero and the TI
        lower bound is zero, the radius is unbounded downstream of the rotor.
    """
    if growth == 0:
        return offset
    if amb_ti_min == 0 or np.isposinf(growth):
        return line_radius(x, offset, np.inf)

    # The growth integrand sqrt(1 + 1/z**2) decreases as z increases.
    # Minimum ambient TI and maximum thrust give the smallest z.
    alpha = c1 * amb_ti_min
    beta = c2 * amb_ti_min / np.sqrt(ct_max)
    b = beta * x / D
    z = alpha + b
    difference = b * (2 * alpha + b) / (np.hypot(1, z) + np.hypot(1, alpha))
    integral = difference + np.arcsinh(1 / alpha) - np.arcsinh(1 / z)
    return offset + (D * growth / beta) * integral
