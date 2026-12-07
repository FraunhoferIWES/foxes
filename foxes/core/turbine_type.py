from __future__ import annotations
# mypy: disable-error-code=override

from abc import abstractmethod
from numbers import Integral, Real
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from foxes.utils import new_instance
import foxes.constants as FC

from .turbine_model import TurbineModel

if TYPE_CHECKING:
    from .model import LoadedData


class TurbineType(TurbineModel):
    """
    Abstract base class for turbine type models.

    Rotor diameter and hub height can be overwritten
    by individual settings in the Turbine object.
    """

    def __init__(
        self,
        name: str | None = None,
        D: float | np.ndarray | None = None,
        H: float | np.ndarray | None = None,
        P_nominal: float | None = None,
        P_unit: str = "kW",
        rho_corr_P: str | None = "wind_speed",
        rho_corr_ct: str | None = None,
        yawm_corr_P: str | None = "wind_speed",
        yawm_corr_ct: str | None = "wind_speed",
        yawm_corr_p_P: float = 1.88,
        yawm_corr_p_ct: float = 1.0,
    ) -> None:
        """
        Parameters
        ----------
        name
            The model name.
        D
            The rotor diameter.
        H
            The hub height.
        P_nominal
            The nominal power in ``P_unit``.
        P_unit
            The power unit, one of ``W``, ``kW``, ``MW``, or ``GW``.
        rho_corr_P
            The air-density correction mode for the power curve.
        rho_corr_ct
            The air-density correction mode for the thrust curve.
        yawm_corr_P
            The yaw-misalignment correction mode for the power curve.
        yawm_corr_ct
            The yaw-misalignment correction mode for the thrust curve.
        yawm_corr_p_P
            The exponent for yaw dependency of power.
        yawm_corr_p_ct
            The exponent for yaw dependency of thrust.
        """
        super().__init__()

        self.name = name if name is not None else type(self).__name__
        self.D = D
        self.H = H
        self._P_nominal = P_nominal
        self._inferred_P_nominal: float | None = None
        self.P_unit = P_unit
        self.rho_corr_P = rho_corr_P
        self.rho_corr_ct = rho_corr_ct
        self.yawm_corr_P = yawm_corr_P
        self.yawm_corr_ct = yawm_corr_ct
        self.yawm_corr_p_P = yawm_corr_p_P
        self.yawm_corr_p_ct = yawm_corr_p_ct
        if P_unit not in FC.P_UNITS:
            raise KeyError(
                f"Turbine type '{self.name}': Unkown P_unit '{P_unit}', expecting {list(FC.P_UNITS.keys())}"
            )

    def __repr__(self) -> str:
        a = f"D={self.D}, H={self.H}, P_nominal={self.P_nominal}, P_unit={self.P_unit}"
        return f"{type(self).__name__}({a})"

    @property
    def P_nominal(self) -> float | None:
        """The nominal power in ``P_unit``, or ``None`` if unavailable.

        An explicit assignment takes precedence over curve-based inference.
        Assign ``None`` to clear the rating and allow inference on the next load.
        """
        return self._inferred_P_nominal if self._P_nominal is None else self._P_nominal

    @P_nominal.setter
    def P_nominal(self, value: float | None) -> None:
        self._P_nominal = value
        if value is None:
            self._inferred_P_nominal = None

    @abstractmethod
    def needs_rews2(self) -> bool:
        """
        Returns flag for requiring REWS2 variable

        Returns
        -------
        needs_rews2
            True if REWS2 is required

        """
        pass

    @abstractmethod
    def needs_rews3(self) -> bool:
        """
        Returns flag for requiring REWS3 variable

        Returns
        -------
        needs_rews3
            True if REWS3 is required

        """
        pass

    def modify_cutin(
        self,
        modify_ct: bool,
        modify_P: bool,
        *,
        loaded_data: LoadedData | None = None,
    ) -> None:
        """
        Modify the data to avoid a discontinuity at cut-in wind speed.

        Parameters
        ----------
        modify_ct
            Flag for modifying the thrust curve.
        modify_P
            Flag for modifying the power curve.
        loaded_data
            Destination for algorithm-owned curves. If omitted, an
            implementation that supports smoothing modifies its own curves.

        Raises
        ------
        NotImplementedError
            If smoothing is requested and the model does not support it.

        """
        if modify_ct or modify_P:
            raise NotImplementedError(
                f"Turbine type '{self.name}': Cut-in smoothing is not supported"
            )

    @staticmethod
    def _smooth_cutin(
        ws: np.ndarray,
        curve: np.ndarray,
        threshold: float,
        steps: int,
        iterations: int,
        mix: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Replace pre-cut-in knots on one curve with a ramp from zero."""
        for option, value, minimum in (
            ("steps", steps, 1),
            ("iterations", iterations, 0),
        ):
            if not isinstance(value, Integral) or value < minimum:
                raise ValueError(f"Cut-in '{option}' must be an integer >= {minimum}")
        if not isinstance(mix, Real) or not 0 <= mix <= 1:
            raise ValueError("Cut-in mixing coefficient must be between 0 and 1")

        cutin = np.flatnonzero(curve >= threshold)
        if not cutin.size or ws[cutin[0]] <= 0.0:
            return ws, curve

        i = cutin[0]
        ramp_ws = np.linspace(0.0, ws[i], steps + 1)
        ramp = np.zeros_like(ramp_ws)
        ramp[-1] = curve[i]
        for _ in range(iterations):
            ramp[1:-1] = mix * ramp[:-2] + (1 - mix) * ramp[2:]
        return np.concatenate((ramp_ws[:-1], ws[i:])), np.concatenate(
            (ramp[:-1], curve[i:])
        )

    def _store_cutin(
        self, loaded_data: LoadedData, target: str, ws: np.ndarray, values: np.ndarray
    ) -> None:
        """Publish a smoothed curve on its own static wind-speed axis."""
        name = self.var(f"cutin_{target}")
        axis = f"{name}_ws"
        loaded_data["coords"][axis] = ws
        loaded_data["data_vars"][name] = ((axis,), values)

    def _cp_peak_power(
        self, ws: np.ndarray, cp: np.ndarray, rho: float | None
    ) -> float | None:
        """Find peak power in the piecewise-linear Cp curve at reference conditions."""
        if rho is None or self.D is None or np.ndim(self.D) != 0:
            return None

        # Check the knots and stationary points of ws**3 times linear Cp.
        peak = np.max(cp * ws**3)
        slopes = np.diff(cp) / np.diff(ws)
        varying = slopes != 0
        start, end = ws[:-1][varying], ws[1:][varying]
        cp_start, slopes = cp[:-1][varying], slopes[varying]
        stationary = 0.75 * (start - cp_start / slopes)
        inside = (stationary > start) & (stationary < end)
        if np.any(inside):
            speed = stationary[inside]
            cp_at_speed = cp_start[inside] + slopes[inside] * (speed - start[inside])
            peak = max(peak, np.max(cp_at_speed * speed**3))
        if ws[0] <= 0 <= ws[-1]:
            peak = max(peak, 0.0)

        area = np.pi * (float(self.D) / 2) ** 2
        return float(0.5 * rho * area * peak / FC.P_UNITS[self.P_unit])

    def get_rho_yawm_corrections(
        self,
        rews_P: np.ndarray,
        rews_ct: np.ndarray,
        rho: np.ndarray | None = None,
        rho_ref: np.ndarray | float | None = None,
        yawm: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, float | np.ndarray, float | np.ndarray]:
        """
        Compute air density and yaw corrections without modifying input speeds.

        Parameters
        ----------
        rews_P
            The equivalent wind speeds for the power curve
        rews_ct
            The equivalent wind speeds for the ct curve
        rho
            The air density values in kg/m^3
        rho_ref
            The finite, positive reference air density in kg/m^3 for the correction
        yawm
            The yaw misalignment values in degrees

        Returns
        -------
        rews_P_corr
            The corrected equivalent wind speeds for the power curve
        rews_ct_corr
            The corrected equivalent wind speeds for the ct curve
        factor_P
            The correction factor for the power curve
        factor_ct
            The correction factor for the ct curve

        Raises
        ------
        ValueError
            If the reference air density is nonpositive or nonfinite.

        """
        if rho_ref is not None and np.any(~np.isfinite(rho_ref) | (rho_ref <= 0)):
            raise ValueError(
                f"Turbine type '{self.name}': Reference air density must be finite and positive"
            )

        factor_P: float | np.ndarray = 1.0
        factor_ct: float | np.ndarray = 1.0

        # compute air density correction for power curve:
        if rho is None or rho_ref is None or self.rho_corr_P is None:
            pass
        elif self.rho_corr_P == "factor":
            factor_P = rho / rho_ref
        elif self.rho_corr_P == "wind_speed":
            rews_P = rews_P * (rho / rho_ref) ** (1.0 / 3.0)
        else:
            raise KeyError(
                f"Turbine type '{self.name}': Unkown rho_corr_P '{self.rho_corr_P}', expecting 'factor', 'wind_speed' or None"
            )

        # compute air density correction for ct curve:
        if rho is None or rho_ref is None or self.rho_corr_ct is None:
            pass
        else:
            raise NotImplementedError(
                f"Turbine type '{self.name}': Air density correction for ct curve not implemented"
            )

        if yawm is None or (self.yawm_corr_P is None and self.yawm_corr_ct is None):
            return rews_P, rews_ct, factor_P, factor_ct

        # Cosine-based yaw correction requires nonnegative inflow projection.
        cosm = np.clip(np.cos(yawm / 180 * np.pi), 0.0, None)
        if self.yawm_corr_P is None:
            pass
        elif self.yawm_corr_P == "factor":
            factor_P *= cosm**self.yawm_corr_p_P
        elif self.yawm_corr_P == "wind_speed":
            rews_P = rews_P * (cosm**self.yawm_corr_p_P) ** (1.0 / 3.0)
        else:
            raise KeyError(
                f"Turbine type '{self.name}': Unkown yawm_corr_P '{self.yawm_corr_P}', expecting 'factor', 'wind_speed' or None"
            )

        if self.yawm_corr_ct is None:
            pass
        elif self.yawm_corr_ct == "factor":
            factor_ct *= cosm**self.yawm_corr_p_ct
        elif self.yawm_corr_ct == "wind_speed":
            rews_ct = rews_ct * (cosm**self.yawm_corr_p_ct) ** 0.5
        else:
            raise KeyError(
                f"Turbine type '{self.name}': Unkown yawm_corr_ct '{self.yawm_corr_ct}', expecting 'factor', 'wind_speed' or None"
            )

        return rews_P, rews_ct, factor_P, factor_ct

    @classmethod
    def new(
        cls,
        ttype_type: str,
        *args: Any,
        **kwargs: Any,
    ) -> TurbineType:
        """
        Run-time turbine type factory.

        Parameters
        ----------
        ttype_type
            The selected derived class name
        args
            Additional parameters for constructor
        kwargs
            Additional parameters for constructor

        """
        return cast(TurbineType, new_instance(cls, ttype_type, *args, **kwargs))
