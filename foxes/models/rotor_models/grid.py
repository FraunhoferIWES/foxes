from __future__ import annotations

import numpy as np
from typing import TYPE_CHECKING, Any

from foxes.core import RotorModel
from foxes.config import config
import foxes.variables as FV

if TYPE_CHECKING:
    from foxes.core.algorithm import Algorithm
    from foxes.core.model import LoadedData


class GridRotor(RotorModel):
    """
    The weighted regular grid rotor model, composed maximally
    of n x n points, possibly kicking out the outside points.
    """

    def __init__(
        self, n: int, reduce: bool = True, nint: int = 200, **kwargs: Any
    ) -> None:
        """
        Parameters
        ----------
        n
            Positive number of points along each side of the grid.
        reduce
            Weight cells by their overlap with the rotor disc and drop cells
            with zero weight. Outside centres with nonzero overlap move to
            the centroid of their in-disc midpoint samples. Otherwise use
            uniform weights on the full grid.
        nint
            Positive number of midpoint samples per axis in boundary cells.
        kwargs
            Addition parameters for the base model
        """
        super().__init__(**kwargs)

        if (
            isinstance(n, (bool, np.bool_))
            or not isinstance(n, (int, np.integer))
            or n < 1
        ):
            raise ValueError(f"{type(self).__name__}: n must be a positive integer")
        if (
            isinstance(nint, (bool, np.bool_))
            or not isinstance(nint, (int, np.integer))
            or nint < 1
        ):
            raise ValueError(f"{type(self).__name__}: nint must be a positive integer")
        self.n = int(n)
        self.reduce = reduce
        self.nint = int(nint)

    def __repr__(self) -> str:
        r = "" if self.reduce else ", reduce=False"
        return f"{type(self).__name__}(n={self.n}){r}"

    def initialize(
        self,
        algo: Algorithm,
        loaded_data: LoadedData | None = None,
        force: bool = False,
        verbosity: int = 0,
    ) -> LoadedData:
        """
        Initializes the model.

        Parameters
        ----------
        algo
            The calculation algorithm
        loaded_data
            Data that has already been loaded, to be extended by this function.
            Keys are "coords", a dict with entries `dim_name_str -> dim_array`;
            "data_vars", a dict with entries `name_str -> (dim_tuple, data_ndarray)`;
            and "extra_data", a dict with non-array additional data.
        force
            Overwrite existing data
        verbosity
            The verbosity level, 0 = silent

        Returns
        -------
        loaded_data
            The loaded data, containing keys "coords", "data_vars", and "extra_data".
            Keys are "coords", a dict with entries `dim_name_str -> dim_array`;
            "data_vars", a dict with entries `name_str -> (dim_tuple, data_ndarray)`;
            and "extra_data", a dict with non-array additional data.

        """
        # Reuse prepared quadrature unless initialization was requested again.
        prepare = force or not self.initialized
        loaded_data = super().initialize(
            algo, loaded_data=loaded_data, force=force, verbosity=verbosity
        )
        if not prepare:
            return loaded_data

        # Store grid points at cell midpoints.
        n_points = self.n * self.n
        delta = 2.0 / self.n
        xvals = -1.0 + (np.arange(self.n) + 0.5) * delta
        x, y = np.meshgrid(xvals, xvals, indexing="ij")
        self.__dpoints = np.zeros((n_points, 3), dtype=config.dtype_double)
        self.__dpoints[:, 1] = x.ravel()
        self.__dpoints[:, 2] = y.ravel()

        if self.reduce:
            # Only cells crossing the disc boundary require midpoint sampling.
            half = delta / 2.0
            abs_x, abs_y = np.abs(x), np.abs(y)
            inside = (abs_x + half) ** 2 + (abs_y + half) ** 2 <= 1.0
            nearest_sq = (
                np.maximum(abs_x - half, 0.0) ** 2 + np.maximum(abs_y - half, 0.0) ** 2
            )
            weights = inside.astype(config.dtype_double)
            offsets = (np.arange(self.nint) + 0.5) * (delta / self.nint)
            for i, j in zip(*np.nonzero(~inside & (nearest_sq < 1.0))):
                sx = x[i, j] - half + offsets
                sy = y[i, j] - half + offsets
                radius_sq = sx[:, None] ** 2 + sy[None, :] ** 2
                valid = radius_sq <= 1.0
                count = np.count_nonzero(valid)
                weights[i, j] = count / self.nint**2
                if count and x[i, j] ** 2 + y[i, j] ** 2 > 1.0:
                    self.__dpoints[i * self.n + j, 1:] = (
                        np.dot(sx, valid.sum(axis=1)) / count,
                        np.dot(sy, valid.sum(axis=0)) / count,
                    )

            # Retain the nonzero cells in grid order and normalize their weights.
            weights = weights.ravel()
            sel = weights > 0.0
            self.__dpoints = self.__dpoints[sel]
            self.__weights = weights[sel]
            self.__weights /= np.sum(self.__weights)
        else:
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
        """
        The number of rotor points

        Returns
        -------
        n_rpoints
            The number of rotor points

        """
        return len(self.__weights)

    def design_points(self) -> np.ndarray:
        """
        The rotor model design points.

        Design points are formulated in rotor plane
        (x,y,z)-coordinates in rotor frame, such that
        - (0,0,0) is the centre point,
        - (1,0,0) is the point radius * n_rotor_axis
        - (0,1,0) is the point radius * n_rotor_side
        - (0,0,1) is the point radius * n_rotor_up

        Returns
        -------
        dpoints
            The design points, shape: (n_points, 3)

        """
        return self.__dpoints

    def rotor_point_weights(self) -> np.ndarray:
        """
        The weights of the rotor points

        Returns
        -------
        weights
            The weights of the rotor points,
            add to one, shape: (n_rpoints,)

        """
        return self.__weights
