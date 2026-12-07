"""Vertical and horizontal rotor quadrature using disc-strip weights."""

from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING, Any

import numpy as np

import foxes.variables as FV
from foxes.config import config
from foxes.core import RotorModel

if TYPE_CHECKING:
    from foxes.core.algorithm import Algorithm
    from foxes.core.model import LoadedData


class _LineRotor(RotorModel):
    """Shared disc-strip quadrature along a rotor-frame axis."""

    def __init__(self, n: int, reduce: bool = True, **kwargs: Any) -> None:
        """
        Parameters
        ----------
        n
            Positive number of evenly spaced points along the rotor diameter.
        reduce
            Weight each point by the exact area of its disc strip.
            Otherwise use uniform weights.
        kwargs
            Additional parameters for :class:`~foxes.core.rotor_model.RotorModel`.
        """
        super().__init__(**kwargs)

        if (
            isinstance(n, (bool, np.bool_))
            or not isinstance(n, (int, np.integer))
            or n < 1
        ):
            raise ValueError(f"{type(self).__name__}: n must be a positive integer")
        self.n = int(n)
        self.reduce = reduce

    def __repr__(self) -> str:
        r = "" if self.reduce else ", reduce=False"
        return f"{type(self).__name__}(n={self.n}){r}"

    @property
    @abstractmethod
    def _line_axis(self) -> int:
        """Index of the sampled axis in rotor-frame coordinates."""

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

        # Place a point at the midpoint of each strip along the sampled axis.
        edges = np.linspace(-1.0, 1.0, self.n + 1)
        self.dpoints = np.zeros((self.n, 3), dtype=config.dtype_double)
        self.dpoints[:, self._line_axis] = 0.5 * (edges[:-1] + edges[1:])

        if self.reduce:
            # Integrate the unit disc's width between strip edges.
            area = edges * np.sqrt(1.0 - edges**2) + np.arcsin(edges)
            self.weights = np.asarray(np.diff(area) / np.pi, dtype=config.dtype_double)
        else:
            self.weights = np.full(self.n, 1.0 / self.n, dtype=config.dtype_double)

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
        return len(self.weights)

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
        return self.dpoints

    def rotor_point_weights(self) -> np.ndarray:
        """
        The weights of the rotor points

        Returns
        -------
        weights
            The weights of the rotor points,
            add to one, shape: (n_rpoints,)

        """
        return self.weights


class VerticalLineRotor(_LineRotor):
    """Vertical rotor quadrature with one point per horizontal disc strip."""

    @property
    def _line_axis(self) -> int:
        return 2


class HorizontalLineRotor(_LineRotor):
    """Horizontal rotor quadrature with one point per vertical disc strip.

    The line runs side to side in the rotor plane and turns with nacelle yaw.
    """

    @property
    def _line_axis(self) -> int:
        return 1
