from functools import partial
from typing import Any, Callable

import numpy as np
from scipy.interpolate import RectBivariateSpline, RegularGridInterpolator


def _evaluate_spline(
    spline: RectBivariateSpline,
    ws: np.ndarray,
    axis: np.ndarray,
    bounds_error: bool,
    fill_value: float | None,
    queries: np.ndarray,
) -> np.ndarray:
    """Apply the spline with the bounds and fill semantics of ``interpn``."""
    q_ws, q_axis = queries.T
    inside_ws = (ws[0] <= q_ws) & (q_ws <= ws[-1])
    inside_axis = (axis[0] <= q_axis) & (q_axis <= axis[-1])
    inside = inside_ws & inside_axis
    if np.all(inside):
        return spline.ev(q_ws, q_axis)
    if bounds_error:
        dimension = 1 if np.all(inside_ws) else 0
        raise ValueError(
            f"One of the requested xi is out of bounds in dimension {dimension}"
        )

    # RectBivariateSpline itself evaluates outside the table, unlike interpn.
    result = np.full(len(queries), fill_value, dtype=float)
    if np.any(inside):
        result[inside] = spline.ev(q_ws[inside], q_axis[inside])
    return result


def _prepare_2d_interpolator(
    ws: np.ndarray,
    axis: np.ndarray,
    values: np.ndarray,
    *,
    method: str = "linear",
    bounds_error: bool = True,
    fill_value: float | None = np.nan,
    **options: Any,
) -> Callable[[np.ndarray], np.ndarray]:
    """Prepare a reusable interpolator for a wind-speed and density or TI grid."""
    if method == "splinef2d":
        if options:
            raise TypeError(
                f"Unexpected splinef2d interpolation options: {list(options)}"
            )
        if not bounds_error and fill_value is None:
            raise ValueError("The method splinef2d does not support extrapolation")
        spline = RectBivariateSpline(ws, axis, values)
        return partial(_evaluate_spline, spline, ws, axis, bounds_error, fill_value)

    # SciPy's linear 2D path produces NaN when both axes have only one point.
    if method == "linear" and values.size == 1:
        method = "nearest"
    return RegularGridInterpolator(
        (ws, axis),
        values,
        method=method,
        bounds_error=bounds_error,
        fill_value=fill_value,
        **options,
    )
