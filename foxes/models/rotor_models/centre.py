from __future__ import annotations

import numpy as np
from typing import TYPE_CHECKING

import foxes.variables as FV
from foxes.config import config
from foxes.core import RotorModel

if TYPE_CHECKING:
    from foxes.core.algorithm import Algorithm
    from foxes.core.data import FData, MData


class CentreRotor(RotorModel):
    """
    The centre rotor model.

    Evaluates states at a single point, located
    at the rotor centre.
    """

    def input_variables(self) -> list[str]:
        """
        The input variables which are required by the model.

        Returns
        -------
        input_vars
            The input variable names

        """
        return [FV.TXYH, FV.YAW]

    def n_rotor_points(self) -> int:
        """
        The number of rotor points

        Returns
        -------
        n_rpoints
            The number of rotor points

        """
        return 1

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
        return np.zeros((1, 3), dtype=config.dtype_double)

    def rotor_point_weights(self) -> np.ndarray:
        """
        The weights of the rotor points

        Returns
        -------
        weights
            The weights of the rotor points,
            add to one, shape: (n_rpoints,)

        """
        return np.ones(1, dtype=config.dtype_double)

    def get_rotor_points(
        self,
        algo: Algorithm,
        mdata: MData,
        fdata: FData,
        downwind_index: int | None = None,
    ) -> np.ndarray:
        """Use rotor centre coordinates directly; see the base method."""
        centres = fdata[FV.TXYH]
        if downwind_index is not None:
            centres = centres[:, downwind_index, None]
        return centres[:, :, None, :]
