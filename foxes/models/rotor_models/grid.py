"""Regular-grid quadrature in the rotor plane."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

import foxes.variables as FV
from foxes.config import config
from foxes.core import RotorModel

if TYPE_CHECKING:
    from foxes.core.algorithm import Algorithm
    from foxes.core.model import LoadedData


class GridRotor(RotorModel):
    """Rotor quadrature on a regular grid with independent axis counts.

    Raises
    ------
    ValueError
        If ``n``, ``m`` (when supplied), or ``nint`` is not a positive integer.
    """

    def __init__(
        self,
        n: int,
        m: int | None = None,
        reduce: bool = True,
        nint: int = 200,
        **kwargs: Any,
    ) -> None:
        """
        Parameters
        ----------
        n
            Number of grid cells along the horizontal rotor-plane axis.
        m
            Number of grid cells along the vertical rotor-plane axis.
            ``None`` uses ``n``.
        reduce
            Weight cells by their overlap with the rotor disc and drop cells
            with zero weight. Outside centres with nonzero overlap move to
            the centroid of their in-disc midpoint samples. Otherwise use
            uniform weights on the full grid.
        nint
            Number of midpoint samples per axis in boundary cells.
        kwargs
            Additional parameters for the base rotor model.
        """
        super().__init__(**kwargs)

        m = n if m is None else m
        for name, count in (("n", n), ("m", m), ("nint", nint)):
            if (
                isinstance(count, (bool, np.bool_))
                or not isinstance(count, (int, np.integer))
                or count < 1
            ):
                raise ValueError(
                    f"{type(self).__name__}: {name} must be a positive integer"
                )
        self.n = int(n)
        self.m = int(m)
        self.reduce = reduce
        self.nint = int(nint)

    def __repr__(self) -> str:
        raw = "" if self.reduce else ", reduce=False"
        return f"{type(self).__name__}(n={self.n}, m={self.m}{raw})"

    def initialize(
        self,
        algo: Algorithm,
        loaded_data: LoadedData | None = None,
        force: bool = False,
        verbosity: int = 0,
    ) -> LoadedData:
        """Prepare the grid design points and weights for rotor evaluation.

        Parameters
        ----------
        algo
            The calculation algorithm.
        loaded_data
            Previously loaded model data, or ``None`` to start a new collection.
        force
            Rebuild the grid even if the model is already initialized.
        verbosity
            The verbosity level, where ``0`` is silent.

        Returns
        -------
        loaded_data
            The base model's loaded data. The prepared grid stays on the rotor.
        """
        # Reuse prepared quadrature unless initialization was requested again.
        prepare = force or not self.initialized
        loaded_data = super().initialize(
            algo, loaded_data=loaded_data, force=force, verbosity=verbosity
        )
        if not prepare:
            return loaded_data

        # Store grid points at cell midpoints.
        n_points = self.n * self.m
        dy, dz = 2.0 / self.n, 2.0 / self.m
        yvals = -1.0 + (np.arange(self.n) + 0.5) * dy
        zvals = -1.0 + (np.arange(self.m) + 0.5) * dz
        y, z = np.meshgrid(yvals, zvals, indexing="ij")
        dpoints = np.zeros((self.n, self.m, 3), dtype=config.dtype_double)
        dpoints[:, :, 1] = y
        dpoints[:, :, 2] = z

        if self.reduce:
            # Only cells crossing the disc boundary require midpoint sampling.
            hy, hz = dy / 2.0, dz / 2.0
            abs_y, abs_z = np.abs(y), np.abs(z)
            inside = (abs_y + hy) ** 2 + (abs_z + hz) ** 2 <= 1.0
            nearest_sq = (
                np.maximum(abs_y - hy, 0.0) ** 2 + np.maximum(abs_z - hz, 0.0) ** 2
            )
            weights = inside.astype(config.dtype_double)
            midpoints = np.arange(self.nint) + 0.5
            y_offsets = midpoints * (dy / self.nint)
            z_offsets = midpoints * (dz / self.nint)
            for i, j in zip(*np.nonzero(~inside & (nearest_sq < 1.0))):
                sy = y[i, j] - hy + y_offsets
                sz = z[i, j] - hz + z_offsets
                radius_sq = sy[:, None] ** 2 + sz[None, :] ** 2
                valid = radius_sq <= 1.0
                count = np.count_nonzero(valid)
                weights[i, j] = count / self.nint**2
                if count and y[i, j] ** 2 + z[i, j] ** 2 > 1.0:
                    dpoints[i, j, 1:] = (
                        np.dot(sy, valid.sum(axis=1)) / count,
                        np.dot(sz, valid.sum(axis=0)) / count,
                    )

            # Retain the nonzero cells in grid order and normalize their weights.
            sel = weights > 0.0
            self.__dpoints = dpoints[sel]
            self.__weights = weights[sel]
            self.__weights /= np.sum(self.__weights)
        else:
            self.__dpoints = dpoints.reshape(n_points, 3)
            self.__weights = np.full(
                n_points, 1.0 / n_points, dtype=config.dtype_double
            )

        return loaded_data

    def input_variables(self) -> list[str]:
        """
        The input variables which are required by the model.

        Returns
        -------
        input_vars
            The input variable names

        """
        return [FV.D, FV.TXYH, FV.YAW]

    def n_rotor_points(self) -> int:
        """The number of retained rotor grid points.

        Returns
        -------
        n_points
            The number of grid cells with positive weight after initialization.
        """
        return len(self.__weights)

    def design_points(self) -> np.ndarray:
        """The retained grid points in rotor-frame coordinates.

        Returns
        -------
        points
            The cached array with dimensions ``(FC.ROTOR_POINT, FC.XYH)``.
            The axial component is zero and the horizontal and vertical
            components are in units of rotor radius. Cells are ordered
            horizontally with the vertical index varying fastest.
        """
        return self.__dpoints

    def rotor_point_weights(self) -> np.ndarray:
        """The normalized weights of the retained grid points.

        Returns
        -------
        weights
            The cached array with dimension ``FC.ROTOR_POINT``, in design-point
            order and summing to one.
        """
        return self.__weights
