"""Rotor quadrature with caller-defined sampling points."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike

import foxes.variables as FV
from foxes.config import config
from foxes.core import RotorModel


class ExplicitRotor(RotorModel):
    """Rotor quadrature with user-supplied design points and weights.

    Raises
    ------
    ValueError
        If the points or weights do not satisfy the stated constraints.
    """

    def __init__(self, points: ArrayLike, weights: ArrayLike, **kwargs: Any) -> None:
        """
        Parameters
        ----------
        points
            Finite design points with shape ``(n_rpoints, 3)``. Coordinates
            are along the rotor axis, side and up in units of rotor radius.
            Points outside the disc are allowed.
        weights
            Finite, nonnegative weights with shape ``(n_rpoints,)`` that
            sum to one. At least one point is required.
        kwargs
            Additional parameters for :class:`~foxes.core.rotor_model.RotorModel`.
        """
        super().__init__(**kwargs)
        self._points = np.array(points, dtype=config.dtype_double, copy=True)
        self._weights = np.array(weights, dtype=config.dtype_double, copy=True)
        if (
            self._points.ndim != 2
            or self._points.shape[1] != 3
            or not len(self._points)
            or not np.all(np.isfinite(self._points))
        ):
            raise ValueError(
                "ExplicitRotor: points must have shape (n_rpoints, 3) and be finite and nonempty"
            )
        if (
            self._weights.shape != (len(self._points),)
            or not np.all(np.isfinite(self._weights))
            or np.any(self._weights < 0)
            or not np.isclose(self._weights.sum(), 1.0)
        ):
            raise ValueError(
                "ExplicitRotor: weights must be finite, nonnegative, match the points, and sum to one"
            )
        self._points.flags.writeable = False
        self._weights.flags.writeable = False

    def input_variables(self) -> list[str]:
        """Return the turbine inputs needed to place the design points."""
        return [FV.D, FV.TXYH, FV.YAW]

    def n_rotor_points(self) -> int:
        """Return the number of design points."""
        return len(self._points)

    def design_points(self) -> np.ndarray:
        """Return the read-only design points with shape ``(n_rpoints, 3)``."""
        return self._points

    def rotor_point_weights(self) -> np.ndarray:
        """Return the read-only quadrature weights with shape ``(n_rpoints,)``."""
        return self._weights
