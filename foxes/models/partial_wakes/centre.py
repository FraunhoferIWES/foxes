from __future__ import annotations

import numpy as np
from typing import TYPE_CHECKING

import foxes.constants as FC
import foxes.variables as FV
from foxes.config import config

from .rotor_points import RotorPoints

if TYPE_CHECKING:
    from foxes.core.algorithm import Algorithm
    from foxes.core.data import FData, MData, TData
    from foxes.core.wake_model import WakeModel


class PartialCentre(RotorPoints):
    """
    Partial wakes calculated only at the
    rotor centre point.
    """

    def wake_point_extent(self, algo: Algorithm) -> tuple[float, bool]:
        """Certify that all wake evaluation stations are at the hub.

        Parameters
        ----------
        algo
            Calculation algorithm.

        Returns
        -------
        extent
            Zero rotor radii and ``True``, since the hub lies in the rotor
            plane. This does not certify finite support for rotor weighting.
        """
        return 0.0, True

    def hub_wake_extent(
        self, algo: Algorithm, fdata: FData
    ) -> np.ndarray | float | None:
        """Certify zero reach for centre-only sampling."""
        return 0.0

    def get_wake_points(
        self, algo: Algorithm, mdata: MData, fdata: FData
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Get the wake calculation points, and their
        weights.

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
        rpoints
            The wake calculation points, shape:
            (n_states, n_turbines, n_tpoints, 3)
        rweights
            The target point weights, shape: (n_tpoints,)

        """
        return fdata[FV.TXYH][:, :, None], np.ones(1, dtype=config.dtype_double)

    def update_tdata(
        self,
        algo: Algorithm,
        mdata: MData,
        fdata: FData,
        tdata: TData,
        amb_rotor_res: dict[str, np.ndarray],
        rotor_weights: np.ndarray,
        wmodels: list[WakeModel],
        downwind_index: int | None = None,
    ) -> None:
        """Refresh centre-point data and the receiving rotor diameters.

        See Also
        --------
        foxes.core.partial_wakes_model.PartialWakesModel.update_tdata
            Arguments and ambient rotor result mapping.

        Notes
        -----
        Store ``FV.D`` on ``(FC.STATE, FC.TARGET, FC.TPOINT)`` so it follows
        contiguous receiver slices. Keep an independent snapshot so a
        diameter change can trigger replay of wakes already accumulated for
        the receiver.
        """
        super().update_tdata(
            algo,
            mdata,
            fdata,
            tdata,
            amb_rotor_res,
            rotor_weights,
            wmodels,
            downwind_index,
        )
        if downwind_index is None:
            tdata.add(
                FV.D, fdata[FV.D][..., None].copy(), (FC.STATE, FC.TARGET, FC.TPOINT)
            )
        else:
            tdata[FV.D][:, downwind_index, 0] = fdata[FV.D][:, downwind_index]

    def map_rotor_results(
        self,
        algo: Algorithm,
        mdata: MData,
        fdata: FData,
        tdata: TData,
        variable: str,
        rotor_res: np.ndarray,
        rotor_weights: np.ndarray,
        downwind_index: int | None = None,
    ) -> np.ndarray:
        """
        Map ambient rotor point results onto target points.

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
        variable
            The variable name to map
        rotor_res
            The results at rotor points, shape:
            (n_states, n_turbines, n_rotor_points) if downwind_index is None,
            otherwise shape: (n_states, n_rotor_points)
        rotor_weights
            The rotor point weights, shape: (n_rotor_points,)
        downwind_index
            The downwind index of the updated turbine,
            if None, maps for all turbines

        Returns
        -------
        res
            The mapped results at target points, shape:
            (n_states, n_targets, n_tpoints) if downwind_index is None,
            otherwise shape: (n_states, n_tpoints)

        """

        if (
            downwind_index is None
            and len(rotor_res.shape) == 3
            and rotor_res.shape[:2]
            == (
                tdata.n_states,
                tdata.n_targets,
            )
        ):
            return np.einsum(
                "str,r->st",
                rotor_res,
                rotor_weights,
            )[:, :, None]

        elif (
            downwind_index is not None
            and len(rotor_res.shape) == 2
            and rotor_res.shape[0] == tdata.n_states
        ):
            return np.einsum(
                "sr,r->s",
                rotor_res,
                rotor_weights,
            )[:, None]

        else:
            return rotor_res
