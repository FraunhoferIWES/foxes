"""Several constructor-defined parallel planes in one output dataset."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import xarray as xr

from .slice_data import SliceData

if TYPE_CHECKING:
    from foxes.core import Algorithm
    from foxes.utils import Dict


class SlicesData(SliceData):
    """Evaluate configured parallel planes using one engine point calculation.

    Configure at least one plane position before initialization.
    The planes must share a rectangular grid in the projected frame,
    within floating-point projection tolerance.

    Raises
    ------
    ValueError
        If normal-axis positions are empty, nonfinite or repeated.
    """

    def __init__(
        self, positions: Sequence[float], plane: str = "xy", **kwargs: Any
    ) -> None:
        """
        Parameters
        ----------
        positions
            Fixed coordinates in metres along the axis perpendicular to ``plane``.
        plane
            ``"xy"``, ``"xz"`` or ``"yz"``.
        kwargs
            Slice fields, reduction, grid and output options. The result is xarray.
        """
        super().__init__(plane=plane, data_format="xarray", **kwargs)
        self.positions = tuple(positions)
        if (
            not self.positions
            or not np.all(np.isfinite(self.positions))
            or len(set(self.positions)) != len(self.positions)
        ):
            raise ValueError(f"{self.name}: positions must be finite and distinct")

    def get_calc_points(self, algo: Algorithm) -> np.ndarray:
        """Build parallel grids for a run without supplied targets.

        Parameters
        ----------
        algo
            Initialized algorithm supplying turbine positions and hub heights.

        Returns
        -------
        points
            Read-only ``(n_points, 3)`` coordinates in configured plane order.

        Raises
        ------
        ValueError
            If the output is uninitialized or running, or farm geometry is missing.
        """
        # Generate one reference plane, then translate it along its normal.
        points = super().get_calc_points(algo)
        normal = np.array([0.0, 0.0, 1.0])
        if self.plane != "xy":
            from foxes.utils import wd2uv

            x_axis = np.append(wd2uv(self._grid_options.get("x_direction", 270)), 0)
            normal = np.cross([0, 0, 1], x_axis) if self.plane == "xz" else x_axis
        current = points[0] @ normal
        translated = np.concatenate(
            [points + (position - current) * normal for position in self.positions]
        )
        translated.setflags(write=False)
        return translated

    def format_payload(
        self,
        algo: Algorithm,
        payload: dict[str, Any],
        collected_results: Dict[str, Any],
    ) -> xr.Dataset:
        """Combine configured planes and write the resulting dataset once.

        Parameters
        ----------
        algo
            Executing algorithm, available to specialized formatters.
        payload
            Combined field arrays and point coordinates, in supplied point order.
        collected_results
            Run-local results containing private formatting and writing options.

        Returns
        -------
        data
            Dataset with the normal-coordinate dimension in ``positions`` order,
            plane dimensions and, for state-resolved results, the state axis.

        Raises
        ------
        ValueError
            If the targets do not form the configured planes on a common grid.
        """
        normal_i = next(i for i, axis in enumerate("xyz") if axis not in self.plane)
        normal = "xyz"[normal_i]
        grid, order = self._grid_data(payload, self.positions)
        plane_orders = order.reshape(len(self.positions), -1)
        # The grid is sorted by normal position; expose the configured order.
        datasets = []
        for position, rank in zip(
            self.positions, np.argsort(np.argsort(self.positions))
        ):
            coordinates = list(grid[:3])
            coordinates[normal_i] = position
            datasets.append(
                self._format_data(
                    payload, collected_results, tuple(coordinates), plane_orders[rank]
                )
            )

        normal_name = collected_results[self.var("label_map")].get(normal, normal)
        normal_scale = collected_results[self.var("normalize")].get(normal, 1)
        result = xr.concat(
            datasets,
            xr.IndexVariable(
                normal_name,
                np.asarray(self.positions) / normal_scale,
            ),
            join="exact",
        )
        result.attrs.pop(normal_name, None)
        result[normal_name].attrs["units"] = "1" if normal_scale != 1 else "m"

        if self.to_file is not None:
            self._write_data(
                result, algo.verbosity, collected_results[self.var("write_pars")]
            )

        return result
