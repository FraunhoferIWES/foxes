from __future__ import annotations

import numpy as np
from typing import TYPE_CHECKING, Any

from foxes.core import WakeFrame
from foxes.utils import wd2uv
from foxes.config import config

import foxes.variables as FV
import foxes.constants as FC

if TYPE_CHECKING:
    from foxes.core.algorithm import Algorithm
    from foxes.core.data import FData, MData, TData


class StraightMeanWD(WakeFrame):
    """Straight wakes with turbine ordering based on the farm-mean wind direction.

    The mean is used only for ordering. Each wake's coordinates use the
    direction at its source turbine.
    """

    def __init__(self, var_wd: str = FV.WD, **kwargs: Any) -> None:
        """
        Parameters
        ----------
        var_wd
            The wind direction variable
        kwargs
            Additional parameters for the base class
        """
        super().__init__(**kwargs)
        self.var_wd = var_wd

    def calc_order(self, algo: Algorithm, mdata: MData, fdata: FData) -> np.ndarray:
        """
        Calculates the order of turbine evaluation.

        This function is executed on a single chunk of data,
        all computations should be based on numpy arrays.

        Parameters
        ----------
        algo
            The calculation algorithm
        mdata
            The model data
        fdata
            The farm data

        Returns
        -------
        order
            The turbine order, shape: (n_states, n_turbines)

        """
        n = np.mean(wd2uv(fdata[self.var_wd], axis=1), axis=-1)
        xy = fdata[FV.TXYH][:, :, :2]
        order = np.argsort(np.einsum("std,sd->st", xy, n), axis=-1)

        return order

    def get_wake_coos(
        self,
        algo: Algorithm,
        mdata: MData,
        fdata: FData,
        tdata: TData,
        downwind_index: int,
    ) -> np.ndarray:
        """
        Calculate wake coordinates of rotor points.

        Parameters
        ----------
        algo
            The calculation algorithm
        mdata
            The model data
        fdata
            The farm data
        tdata
            The target point data
        downwind_index
            The index of the wake causing turbine
            in the downwind order

        Returns
        -------
        wake_coos
            Downwind, crosswind and vertical coordinates in metres, after
            wake deflection. Shape: ``(FC.STATE, FC.TARGET, FC.TPOINT, 3)``.

        """
        targets = tdata[FC.TARGETS]
        source = fdata[FV.TXYH][:, downwind_index, None, None, :]
        dx = targets[..., 0] - source[..., 0]
        dy = targets[..., 1] - source[..., 1]
        wd = fdata[self.var_wd][:, downwind_index]
        wind = wd2uv(wd, axis=-1).astype(config.dtype_double, copy=False)
        nx, ny = wind.T[:, :, None, None]

        coos = np.empty(targets.shape, dtype=np.result_type(dx.dtype, wind.dtype))
        x, y, z = np.moveaxis(coos, -1, 0)

        # Reuse the vertical output plane as scratch for the two horizontal sums.
        with np.errstate(invalid="ignore", over="ignore", under="ignore"):
            np.multiply(dx, nx, out=x)
            np.multiply(dy, ny, out=z)
            np.add(x, z, out=x)
            np.multiply(dx, -ny, out=y)
            np.multiply(dy, nx, out=z)
            np.add(y, z, out=y)

        np.subtract(targets[..., 2], source[..., 2], out=z)

        # Preserve NaNs from the zero-weighted terms in the original projection.
        invalid_height = ~np.isfinite(z)
        np.copyto(x, np.nan, where=invalid_height)
        np.copyto(y, np.nan, where=invalid_height)
        np.copyto(z, np.nan, where=~np.isfinite(dx) | ~np.isfinite(dy))
        del dx, dy, invalid_height

        wdfl = algo.wake_deflection
        assert wdfl is not None, "Wake deflection model not initialized"
        return wdfl.calc_deflection(algo, mdata, fdata, tdata, downwind_index, coos)

    def get_centreline_points(
        self,
        algo: Algorithm,
        mdata: MData,
        fdata: FData,
        downwind_index: int,
        x: np.ndarray,
    ) -> np.ndarray:
        """
        Gets the points along the centreline for given
        values of x.

        Parameters
        ----------
        algo
            The calculation algorithm
        mdata
            The model data
        fdata
            The farm data
        downwind_index
            The index in the downwind order
        x
            The wake frame x coordinates, shape: (n_states, n_points)

        Returns
        -------
        points
            The centreline points, shape: (n_states, n_points, 3)

        """
        wd = fdata[self.var_wd][:, downwind_index]
        n = np.append(wd2uv(wd, axis=-1), np.zeros_like(wd)[:, None], axis=-1)

        xyz = fdata[FV.TXYH][:, downwind_index]
        return xyz[:, None, :] + x[:, :, None] * n[:, None, :]
